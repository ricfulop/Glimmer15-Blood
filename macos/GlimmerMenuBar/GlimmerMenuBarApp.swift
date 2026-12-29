import AppKit
import CryptoKit
import Foundation
import Metal
import SwiftUI

enum GlimmerProfile: String, CaseIterable, Identifiable {
    case auto = "auto"
    case gb16 = "16gb"
    case gb24 = "24gb"
    case gb32 = "32gb"
    case gb128 = "128gb"

    var id: String { rawValue }

    var displayName: String {
        switch self {
        case .auto: return "Auto (Recommended)"
        case .gb16: return "16 GB · UD-IQ2_XXS (~10.2 GiB)"
        case .gb24: return "24 GB · UD-Q2_K_XL + DFlash"
        case .gb32: return "32 GB · 8-Batch + 64K"
        case .gb128: return "64–128 GB · 256K Context"
        }
    }

    var shortBadge: String {
        switch self {
        case .auto: return "Auto"
        case .gb16: return "16 GB Edition"
        case .gb24: return "24 GB"
        case .gb32: return "32 GB"
        case .gb128: return "128 GB"
        }
    }
}

struct DownloadSpec {
    let label: String
    let url: URL
    let destination: URL
    let checksumKey: String
}

struct HealthSnapshot: Decodable {
    let status: String
    let engine: String?
    let model: String?
    let quant: String?
    let gpu_alloc_mib: Int?
    let working_set_mib: Int?
    let prefill_chunk: Int?
    let max_prefix: Int?
    let max_batch: Int?
    let metal4_nax: Bool?
    let dflash: Bool?
    let mmproj: Bool?
}

final class DownloadDelegateBridge: NSObject, URLSessionDownloadDelegate {
    var onProgress: ((Int64, Int64) -> Void)?
    var onFinished: ((Result<URL, Error>) -> Void)?

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didWriteData bytesWritten: Int64,
        totalBytesWritten: Int64,
        totalBytesExpectedToWrite: Int64
    ) {
        onProgress?(totalBytesWritten, totalBytesExpectedToWrite)
    }

    func urlSession(
        _ session: URLSession,
        downloadTask: URLSessionDownloadTask,
        didFinishDownloadingTo location: URL
    ) {
        let tmpCopy = FileManager.default.temporaryDirectory
            .appendingPathComponent("glimmer-dl-\(UUID().uuidString).part")
        do {
            try FileManager.default.moveItem(at: location, to: tmpCopy)
            onFinished?(.success(tmpCopy))
        } catch {
            onFinished?(.failure(error))
        }
    }

    func urlSession(
        _ session: URLSession,
        task: URLSessionTask,
        didCompleteWithError error: Error?
    ) {
        if let error = error {
            onFinished?(.failure(error))
        }
    }
}

@MainActor
final class GlimmerManager: ObservableObject {
    @Published var selectedProfile: GlimmerProfile = .auto {
        didSet {
            UserDefaults.standard.set(selectedProfile.rawValue, forKey: "selectedProfile")
            syncProfileDefaults()
        }
    }
    @Published var enableOllamaPort: Bool = true {
        didSet { UserDefaults.standard.set(enableOllamaPort, forKey: "enableOllamaPort") }
    }
    @Published var enableVision: Bool = false {
        didSet { UserDefaults.standard.set(enableVision, forKey: "enableVision") }
    }
    @Published var launchAtLogin: Bool = false

    @Published var isRunning: Bool = false
    @Published var isManagedProcess: Bool = false
    @Published var isStarting: Bool = false
    @Published var isDownloading: Bool = false
    @Published var downloadLabel: String = ""
    @Published var downloadFraction: Double = 0.0
    @Published var downloadDetail: String = ""
    @Published var statusMessage: String = ""
    @Published var errorMessage: String = ""
    @Published var health: HealthSnapshot? = nil

    let hostRAMGB: Int
    let gpuName: String
    let metalWorkingSetMiB: Int
    let recommendedProfile: GlimmerProfile
    let dataDir: URL
    let logFile: URL

    private var serverProcess: Process?
    private var pollTimer: Timer?
    private var activeSession: URLSession?
    private var activeTask: URLSessionDownloadTask?
    private var cancelledDownload = false

    private let hfMainRepo = "ric-fulop/MIT-CBA-Glimmer15-Blood"
    private let hfUnslothRepo = "unsloth/Muse-Glimmer-1.5-30B-GGUF"
    private let iq2File = "Muse-Glimmer-1.5-30B-UD-IQ2_XXS.gguf"
    private let q2File = "Muse-Glimmer-1.5-30B-UD-Q2_K_XL.gguf"
    private let dflashFile = "dflash-Muse-Glimmer-1.5-30B-INT4-Q4_K.gguf"
    private let mmprojFile = "mmproj-Muse-Glimmer-1.5-30B-INT4.gguf"

    init() {
        let memBytes = ProcessInfo.processInfo.physicalMemory
        let gb = Int(memBytes / (1024 * 1024 * 1024))
        self.hostRAMGB = gb

        if let dev = MTLCreateSystemDefaultDevice() {
            self.gpuName = dev.name
            self.metalWorkingSetMiB = Int(dev.recommendedMaxWorkingSetSize / (1024 * 1024))
        } else {
            self.gpuName = "Apple Silicon GPU"
            self.metalWorkingSetMiB = (gb * 2 / 3) * 1024
        }

        if gb <= 18 {
            self.recommendedProfile = .gb16
        } else if gb <= 28 {
            self.recommendedProfile = .gb24
        } else if gb <= 48 {
            self.recommendedProfile = .gb32
        } else {
            self.recommendedProfile = .gb128
        }

        let home = FileManager.default.homeDirectoryForCurrentUser
        let customDir = ProcessInfo.processInfo.environment["GLIMMER_BLOOD_DIR"]
        self.dataDir = customDir.map { URL(fileURLWithPath: $0) }
            ?? home.appendingPathComponent("models/glimmer15-blood")
        self.logFile = self.dataDir.appendingPathComponent("server.log")

        if let saved = UserDefaults.standard.string(forKey: "selectedProfile"),
           let prof = GlimmerProfile(rawValue: saved) {
            self.selectedProfile = prof
        }
        if UserDefaults.standard.object(forKey: "enableOllamaPort") != nil {
            self.enableOllamaPort = UserDefaults.standard.bool(forKey: "enableOllamaPort")
        }
        if UserDefaults.standard.object(forKey: "enableVision") != nil {
            self.enableVision = UserDefaults.standard.bool(forKey: "enableVision")
        } else {
            self.enableVision = (self.recommendedProfile != .gb16)
        }
        self.launchAtLogin = FileManager.default.fileExists(atPath: Self.launchAgentURL().path)

        startPolling()
        Task { await refreshHealth() }
    }

    var effectiveProfile: GlimmerProfile {
        selectedProfile == .auto ? recommendedProfile : selectedProfile
    }

    var expectedModelURL: URL {
        let file = effectiveProfile == .gb16 ? iq2File : q2File
        return dataDir.appendingPathComponent("gguf").appendingPathComponent(file)
    }

    var expectedDflashURL: URL {
        dataDir.appendingPathComponent("gguf").appendingPathComponent(dflashFile)
    }

    var expectedMmprojURL: URL {
        dataDir.appendingPathComponent("gguf").appendingPathComponent(mmprojFile)
    }

    var usesDflash: Bool {
        effectiveProfile != .gb16
    }

    var missingDownloads: [DownloadSpec] {
        var list: [DownloadSpec] = []
        let ggufDir = dataDir.appendingPathComponent("gguf")
        let fm = FileManager.default
        if effectiveProfile == .gb16 {
            if !fm.fileExists(atPath: expectedModelURL.path) {
                list.append(DownloadSpec(
                    label: "UD-IQ2_XXS (10.0 GB)",
                    url: URL(string: "https://huggingface.co/\(hfUnslothRepo)/resolve/main/\(iq2File)?download=true")!,
                    destination: ggufDir.appendingPathComponent(iq2File),
                    checksumKey: "gguf/\(iq2File)"
                ))
            }
        } else {
            if !fm.fileExists(atPath: expectedModelURL.path) {
                list.append(DownloadSpec(
                    label: "UD-Q2_K_XL (12.4 GB)",
                    url: URL(string: "https://huggingface.co/\(hfMainRepo)/resolve/main/gguf/\(q2File)?download=true")!,
                    destination: ggufDir.appendingPathComponent(q2File),
                    checksumKey: "gguf/\(q2File)"
                ))
            }
            if !fm.fileExists(atPath: expectedDflashURL.path) {
                list.append(DownloadSpec(
                    label: "DFlash-2 Drafter (1.9 GB)",
                    url: URL(string: "https://huggingface.co/\(hfMainRepo)/resolve/main/gguf/\(dflashFile)?download=true")!,
                    destination: ggufDir.appendingPathComponent(dflashFile),
                    checksumKey: "gguf/\(dflashFile)"
                ))
            }
        }
        if enableVision && !fm.fileExists(atPath: expectedMmprojURL.path) {
            list.append(DownloadSpec(
                label: "ViT-G/14 Vision (1.7 GB)",
                url: URL(string: "https://huggingface.co/\(hfMainRepo)/resolve/main/gguf/\(mmprojFile)?download=true")!,
                destination: ggufDir.appendingPathComponent(mmprojFile),
                checksumKey: "gguf/\(mmprojFile)"
            ))
        }
        return list
    }

    var estimatedFootprintLabel: String {
        switch effectiveProfile {
        case .gb16, .auto:
            return "~10.24 GiB GPU (< 10.67 GiB limit)"
        case .gb24:
            return "~14.1 GiB GPU (DFlash-2 + 4-batch)"
        case .gb32:
            return "~14.1 GiB GPU (DFlash-2 + 8-batch)"
        case .gb128:
            return "~14.6 GiB GPU (256K paged KV)"
        }
    }

    private func syncProfileDefaults() {
        if effectiveProfile == .gb16 {
            enableVision = FileManager.default.fileExists(atPath: expectedMmprojURL.path)
        }
    }

    func resolveBloodBinary() -> URL? {
        let fm = FileManager.default
        if let res = Bundle.main.resourceURL {
            let bundled = res.appendingPathComponent("bin/blood_cpp")
            if fm.isExecutableFile(atPath: bundled.path) { return bundled }
        }
        let local = dataDir.appendingPathComponent("bin/blood_cpp")
        if fm.isExecutableFile(atPath: local.path) { return local }
        let brew = URL(fileURLWithPath: "/opt/homebrew/bin/blood_cpp")
        if fm.isExecutableFile(atPath: brew.path) { return brew }
        return nil
    }

    func loadChecksums() -> [String: String] {
        var map: [String: String] = [:]
        var candidates: [URL] = []
        if let res = Bundle.main.resourceURL {
            candidates.append(res.appendingPathComponent("SHA256SUMS"))
        }
        candidates.append(dataDir.appendingPathComponent("SHA256SUMS"))
        for url in candidates {
            if let text = try? String(contentsOf: url, encoding: .utf8) {
                for line in text.split(separator: "\n") {
                    let parts = line.split(whereSeparator: { $0 == " " || $0 == "\t" })
                    if parts.count >= 2 {
                        map[String(parts[1])] = String(parts[0])
                    }
                }
                if !map.isEmpty { break }
            }
        }
        return map
    }

    func startPolling() {
        pollTimer?.invalidate()
        pollTimer = Timer.scheduledTimer(withTimeInterval: 3.0, repeats: true) { [weak self] _ in
            guard let self else { return }
            Task { @MainActor in
                await self.refreshHealth()
            }
        }
    }

    func refreshHealth() async {
        guard let url = URL(string: "http://127.0.0.1:8000/health") else { return }
        var req = URLRequest(url: url)
        req.timeoutInterval = 1.2
        do {
            let (data, resp) = try await URLSession.shared.data(for: req)
            if let http = resp as? HTTPURLResponse, http.statusCode == 200 {
                let snap = try JSONDecoder().decode(HealthSnapshot.self, from: data)
                self.health = snap
                self.isRunning = true
                self.isStarting = false
                return
            }
        } catch {
            // server not listening
        }
        if let proc = serverProcess, proc.isRunning {
            self.isRunning = false
        } else {
            self.serverProcess = nil
            self.isManagedProcess = false
            self.isRunning = false
            self.health = nil
        }
    }

    func downloadAndStart() {
        errorMessage = ""
        statusMessage = ""
        let pending = missingDownloads
        if pending.isEmpty {
            startServer()
            return
        }
        isDownloading = true
        cancelledDownload = false
        Task {
            do {
                try FileManager.default.createDirectory(
                    at: dataDir.appendingPathComponent("gguf"),
                    withIntermediateDirectories: true
                )
                let checksums = loadChecksums()
                for (idx, item) in pending.enumerated() {
                    if cancelledDownload { throw CancellationError() }
                    downloadLabel = "Downloading \(idx + 1)/\(pending.count): \(item.label)"
                    downloadFraction = 0
                    downloadDetail = "Connecting to Hugging Face..."
                    let tmpFile = try await downloadFile(url: item.url)
                    if cancelledDownload {
                        try? FileManager.default.removeItem(at: tmpFile)
                        throw CancellationError()
                    }
                    if let expected = checksums[item.checksumKey] {
                        downloadLabel = "Verifying SHA-256: \(item.label)"
                        downloadDetail = "Checking integrity..."
                        let actual = try await Task.detached(priority: .utility) {
                            try Self.sha256File(url: tmpFile)
                        }.value
                        if actual != expected {
                            try? FileManager.default.removeItem(at: tmpFile)
                            throw NSError(
                                domain: "Glimmer15Blood",
                                code: 2,
                                userInfo: [NSLocalizedDescriptionKey: "SHA-256 mismatch for \(item.label)"]
                            )
                        }
                    }
                    if FileManager.default.fileExists(atPath: item.destination.path) {
                        try FileManager.default.removeItem(at: item.destination)
                    }
                    try FileManager.default.moveItem(at: tmpFile, to: item.destination)
                }
                isDownloading = false
                downloadLabel = ""
                downloadDetail = ""
                startServer()
            } catch is CancellationError {
                isDownloading = false
                downloadLabel = ""
                downloadDetail = ""
                statusMessage = "Download cancelled."
            } catch {
                isDownloading = false
                downloadLabel = ""
                downloadDetail = ""
                errorMessage = error.localizedDescription
            }
        }
    }

    func cancelDownload() {
        cancelledDownload = true
        activeTask?.cancel()
        activeSession?.invalidateAndCancel()
        activeTask = nil
        activeSession = nil
    }

    private func downloadFile(url: URL) async throws -> URL {
        try await withCheckedThrowingContinuation { cont in
            let delegate = DownloadDelegateBridge()
            var finished = false
            delegate.onProgress = { [weak self] written, expected in
                Task { @MainActor in
                    guard let self else { return }
                    if expected > 0 {
                        self.downloadFraction = Double(written) / Double(expected)
                        let wGB = Double(written) / 1_073_741_824.0
                        let tGB = Double(expected) / 1_073_741_824.0
                        self.downloadDetail = String(format: "%.2f / %.2f GiB (%.0f%%)", wGB, tGB, self.downloadFraction * 100)
                    } else {
                        let wMB = Double(written) / 1_048_576.0
                        self.downloadDetail = String(format: "%.0f MiB downloaded", wMB)
                    }
                }
            }
            delegate.onFinished = { [weak self] result in
                guard !finished else { return }
                finished = true
                Task { @MainActor in
                    self?.activeTask = nil
                    self?.activeSession?.finishTasksAndInvalidate()
                    self?.activeSession = nil
                }
                switch result {
                case .success(let fileURL): cont.resume(returning: fileURL)
                case .failure(let err): cont.resume(throwing: err)
                }
            }
            let session = URLSession(configuration: .default, delegate: delegate, delegateQueue: nil)
            let task = session.downloadTask(with: url)
            self.activeSession = session
            self.activeTask = task
            task.resume()
        }
    }

    nonisolated static func sha256File(url: URL) throws -> String {
        let fh = try FileHandle(forReadingFrom: url)
        defer { try? fh.close() }
        var hasher = SHA256()
        while autoreleasepool(invoking: {
            let chunk = fh.readData(ofLength: 4 * 1024 * 1024)
            if chunk.isEmpty { return false }
            hasher.update(data: chunk)
            return true
        }) {}
        return hasher.finalize().map { String(format: "%02x", $0) }.joined()
    }

    func startServer() {
        errorMessage = ""
        statusMessage = ""
        guard let binURL = resolveBloodBinary() else {
            errorMessage = "Could not locate blood_cpp binary."
            return
        }
        guard FileManager.default.fileExists(atPath: expectedModelURL.path) else {
            errorMessage = "Model weights missing. Click Download & Start."
            return
        }

        do {
            try FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: logFile.path, contents: nil)
        } catch {
            errorMessage = "Cannot create \(dataDir.path): \(error.localizedDescription)"
            return
        }

        let prof = effectiveProfile
        var args: [String] = [
            "serve", expectedModelURL.path,
            "--model-name", "muse-glimmer-1.5-30b-rlm",
            "--host", "127.0.0.1",
            "--port", "8000"
        ]
        switch prof {
        case .gb16, .auto:
            args += ["--max-prefix", "32768", "--max-tail", "4096", "--max-batch", "1", "--prefill-chunk", "128", "--prefix-cache-slots", "4"]
        case .gb24:
            args += ["--max-prefix", "32768", "--max-tail", "1024", "--max-batch", "4", "--prefix-cache-slots", "8"]
        case .gb32:
            args += ["--max-prefix", "65536", "--max-tail", "1024", "--max-batch", "8", "--prefix-cache-slots", "8"]
        case .gb128:
            args += ["--max-prefix", "262144", "--max-tail", "2048", "--max-batch", "8", "--prefix-cache-slots", "8"]
        }
        if enableOllamaPort {
            args += ["--ollama-port", "11434"]
        }
        if usesDflash && FileManager.default.fileExists(atPath: expectedDflashURL.path) {
            args += ["--dflash", expectedDflashURL.path]
        }
        if enableVision && FileManager.default.fileExists(atPath: expectedMmprojURL.path) {
            args += ["--mmproj", expectedMmprojURL.path]
        }

        let proc = Process()
        proc.executableURL = binURL
        proc.arguments = args
        if let fh = try? FileHandle(forWritingTo: logFile) {
            fh.seekToEndOfFile()
            proc.standardOutput = fh
            proc.standardError = fh
        }
        proc.terminationHandler = { [weak self] _ in
            Task { @MainActor in
                self?.serverProcess = nil
                self?.isManagedProcess = false
                self?.isStarting = false
                await self?.refreshHealth()
            }
        }
        do {
            try proc.run()
            self.serverProcess = proc
            self.isManagedProcess = true
            self.isStarting = true
            self.statusMessage = "Starting \(prof.shortBadge)..."
            Task {
                for _ in 0..<24 {
                    try? await Task.sleep(nanoseconds: 250_000_000)
                    await refreshHealth()
                    if isRunning {
                        statusMessage = "Server ready."
                        return
                    }
                }
            }
        } catch {
            errorMessage = "Failed to launch server: \(error.localizedDescription)"
        }
    }

    func stopServer() {
        errorMessage = ""
        if let proc = serverProcess, proc.isRunning {
            proc.terminate()
            serverProcess = nil
            isManagedProcess = false
            isRunning = false
            health = nil
            statusMessage = "Server stopped."
            return
        }
        // Also stop externally started blood_cpp serve if user explicitly clicks Stop.
        let killer = Process()
        killer.executableURL = URL(fileURLWithPath: "/usr/bin/pkill")
        killer.arguments = ["-f", "blood_cpp serve"]
        try? killer.run()
        killer.waitUntilExit()
        isRunning = false
        health = nil
        statusMessage = "Server stopped."
    }

    func copyOpenAIURL() {
        NSPasteboard.general.clearContents()
        NSPasteboard.general.setString("http://127.0.0.1:8000/v1", forType: .string)
        statusMessage = "Copied http://127.0.0.1:8000/v1"
    }

    func configureOpenCode() {
        let fm = FileManager.default
        let cfgDir = fm.homeDirectoryForCurrentUser.appendingPathComponent(".config/opencode")
        let cfgURL = cfgDir.appendingPathComponent("opencode.json")
        do {
            try fm.createDirectory(at: cfgDir, withIntermediateDirectories: true)
            var root: [String: Any] = [:]
            if let data = try? Data(contentsOf: cfgURL),
               let obj = try JSONSerialization.jsonObject(with: data) as? [String: Any] {
                root = obj
            }
            var providers = (root["providers"] as? [String: Any]) ?? [:]
            let prof = effectiveProfile
            let ctx: Int = (prof == .gb16 || prof == .gb24) ? 32768 : (prof == .gb32 ? 65536 : 131072)
            let inputs = enableVision ? ["text", "image"] : ["text"]
            let title = prof == .gb16
                ? "Muse Glimmer 1.5 30B (16 GB Edition · UD-IQ2_XXS · Local Metal)"
                : "Muse Glimmer 1.5 30B RLM (Local Metal + Vision + DFlash-2)"
            providers["muse-inference"] = [
                "name": "Muse Inference",
                "package": "@opencode/ai/providers/openai-compatible",
                "settings": [
                    "baseURL": "http://127.0.0.1:8000/v1",
                    "apiKey": "muse-inference"
                ],
                "models": [
                    "muse-glimmer-1.5-30b-rlm": [
                        "name": title,
                        "limit": ["context": ctx, "output": 4096],
                        "capabilities": [
                            "input": inputs,
                            "output": ["text"],
                            "tools": true,
                            "reasoning": [
                                "supported": true,
                                "effort": ["low", "medium", "high", "xhigh"]
                            ]
                        ],
                        "compatibility": [
                            "maxTokensField": "max_tokens",
                            "supportsPromptCacheKey": false
                        ],
                        "settings": ["reasoningEffort": "medium"]
                    ]
                ]
            ]
            root["providers"] = providers
            let out = try JSONSerialization.data(withJSONObject: root, options: [.prettyPrinted, .sortedKeys])
            try out.write(to: cfgURL, options: .atomic)
            statusMessage = "Configured ~/.config/opencode/opencode.json (\(prof.shortBadge))."
            errorMessage = ""
        } catch {
            errorMessage = "OpenCode config failed: \(error.localizedDescription)"
        }
    }

    func openLogs() {
        if !FileManager.default.fileExists(atPath: logFile.path) {
            try? FileManager.default.createDirectory(at: dataDir, withIntermediateDirectories: true)
            FileManager.default.createFile(atPath: logFile.path, contents: nil)
        }
        NSWorkspace.shared.open(logFile)
    }

    static func launchAgentURL() -> URL {
        FileManager.default.homeDirectoryForCurrentUser
            .appendingPathComponent("Library/LaunchAgents/org.mitcba.glimmer15-blood.menubar.plist")
    }

    func setLaunchAtLogin(_ enabled: Bool) {
        let plistURL = Self.launchAgentURL()
        if !enabled {
            try? FileManager.default.removeItem(at: plistURL)
            launchAtLogin = false
            return
        }
        guard let execPath = Bundle.main.executablePath else { return }
        let dict: [String: Any] = [
            "Label": "org.mitcba.glimmer15-blood.menubar",
            "ProgramArguments": [execPath],
            "RunAtLoad": true
        ]
        do {
            try FileManager.default.createDirectory(
                at: plistURL.deletingLastPathComponent(),
                withIntermediateDirectories: true
            )
            let data = try PropertyListSerialization.data(fromPropertyList: dict, format: .xml, options: 0)
            try data.write(to: plistURL, options: .atomic)
            launchAtLogin = true
        } catch {
            errorMessage = "Launch at Login failed: \(error.localizedDescription)"
        }
    }

    func shutdownForQuit() {
        if isManagedProcess, let proc = serverProcess, proc.isRunning {
            proc.terminate()
        }
    }
}

struct MenuPopoverView: View {
    @ObservedObject var mgr: GlimmerManager

    var body: some View {
        VStack(alignment: .leading, spacing: 10) {
            HStack {
                Circle()
                    .fill(mgr.isRunning ? Color.green : (mgr.isStarting || mgr.isDownloading ? Color.orange : Color.secondary.opacity(0.5)))
                    .frame(width: 9, height: 9)
                Text("Glimmer15-Blood")
                    .font(.headline)
                Spacer()
                Text(mgr.isRunning ? "Running" : (mgr.isStarting ? "Starting..." : "Stopped"))
                    .font(.caption)
                    .foregroundStyle(.secondary)
            }

            VStack(alignment: .leading, spacing: 3) {
                Text("\(mgr.gpuName) · \(mgr.hostRAMGB) GB RAM")
                    .font(.caption)
                    .foregroundStyle(.primary)
                Text("Metal working set: \(String(format: "%.2f", Double(mgr.metalWorkingSetMiB) / 1024.0)) GiB · Rec: \(mgr.recommendedProfile.shortBadge)")
                    .font(.caption2)
                    .foregroundStyle(.secondary)
            }

            if let h = mgr.health, let alloc = h.gpu_alloc_mib, let ws = h.working_set_mib, ws > 0 {
                let ratio = min(1.2, Double(alloc) / Double(ws))
                VStack(alignment: .leading, spacing: 4) {
                    HStack {
                        Text("GPU Memory: \(String(format: "%.2f", Double(alloc)/1024.0)) / \(String(format: "%.2f", Double(ws)/1024.0)) GiB")
                            .font(.caption2)
                            .foregroundStyle(alloc > ws ? .red : .secondary)
                        Spacer()
                        if let q = h.quant {
                            Text(q)
                                .font(.caption2.monospaced())
                                .padding(.horizontal, 5)
                                .padding(.vertical, 1)
                                .background(Color.accentColor.opacity(0.15))
                                .cornerRadius(4)
                        }
                    }
                    ProgressView(value: min(1.0, ratio))
                        .tint(alloc > ws ? .red : (ratio > 0.92 ? .orange : .green))
                    HStack(spacing: 6) {
                        if h.metal4_nax == true { badge("Metal 4 NAX") }
                        if h.dflash == true { badge("DFlash-2") }
                        if h.mmproj == true { badge("Vision") }
                        if let pc = h.prefill_chunk { badge("chunk=\(pc)") }
                    }
                }
            }

            Divider()

            VStack(alignment: .leading, spacing: 6) {
                Text("Memory Profile")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Picker("Profile", selection: $mgr.selectedProfile) {
                    ForEach(GlimmerProfile.allCases) { prof in
                        Text(prof.displayName).tag(prof)
                    }
                }
                .labelsHidden()
                .disabled(mgr.isRunning || mgr.isDownloading)

                Text(mgr.estimatedFootprintLabel)
                    .font(.caption2)
                    .foregroundStyle(.secondary)

                Toggle("Ollama Auto-Discovery (port 11434)", isOn: $mgr.enableOllamaPort)
                    .font(.caption)
                    .disabled(mgr.isRunning || mgr.isDownloading)

                Toggle("On-Demand Vision (ViT-G/14, 0 B idle VRAM)", isOn: $mgr.enableVision)
                    .font(.caption)
                    .disabled(mgr.isRunning || mgr.isDownloading)
            }

            if mgr.isDownloading {
                VStack(alignment: .leading, spacing: 4) {
                    Text(mgr.downloadLabel)
                        .font(.caption)
                    ProgressView(value: mgr.downloadFraction)
                    HStack {
                        Text(mgr.downloadDetail)
                            .font(.caption2)
                            .foregroundStyle(.secondary)
                        Spacer()
                        Button("Cancel") { mgr.cancelDownload() }
                            .font(.caption2)
                    }
                }
            } else {
                HStack(spacing: 8) {
                    if mgr.isRunning {
                        Button("Stop Server") { mgr.stopServer() }
                            .buttonStyle(.borderedProminent)
                            .tint(.red)
                    } else {
                        let missing = mgr.missingDownloads
                        Button(missing.isEmpty ? "Start Server" : "Download & Start") {
                            mgr.downloadAndStart()
                        }
                        .buttonStyle(.borderedProminent)
                        .disabled(mgr.isStarting)
                    }
                    Button("Logs") { mgr.openLogs() }
                        .buttonStyle(.bordered)
                }
            }

            Divider()

            VStack(alignment: .leading, spacing: 6) {
                Text("Endpoints & Clients")
                    .font(.caption)
                    .foregroundStyle(.secondary)
                Text("OpenAI: http://127.0.0.1:8000/v1")
                    .font(.caption2.monospaced())
                if mgr.enableOllamaPort {
                    Text("Ollama: http://127.0.0.1:11434")
                        .font(.caption2.monospaced())
                }
                HStack(spacing: 8) {
                    Button("Copy OpenAI URL") { mgr.copyOpenAIURL() }
                        .font(.caption)
                    Button("Setup OpenCode") { mgr.configureOpenCode() }
                        .font(.caption)
                }
            }

            if !mgr.statusMessage.isEmpty {
                Text(mgr.statusMessage)
                    .font(.caption2)
                    .foregroundStyle(.green)
            }
            if !mgr.errorMessage.isEmpty {
                Text(mgr.errorMessage)
                    .font(.caption2)
                    .foregroundStyle(.red)
                    .fixedSize(horizontal: false, vertical: true)
            }

            Divider()

            HStack {
                Toggle("Launch at Login", isOn: Binding(
                    get: { mgr.launchAtLogin },
                    set: { mgr.setLaunchAtLogin($0) }
                ))
                .font(.caption)
                Spacer()
                Button("Quit") {
                    mgr.shutdownForQuit()
                    NSApp.terminate(nil)
                }
                .font(.caption)
            }
        }
        .padding(14)
        .frame(width: 330)
    }

    private func badge(_ text: String) -> some View {
        Text(text)
            .font(.system(size: 10, weight: .medium, design: .monospaced))
            .padding(.horizontal, 5)
            .padding(.vertical, 2)
            .background(Color.secondary.opacity(0.15))
            .cornerRadius(4)
    }
}

@main
struct GlimmerMenuBarApp: App {
    @StateObject private var mgr = GlimmerManager()

    var body: some Scene {
        MenuBarExtra {
            MenuPopoverView(mgr: mgr)
        } label: {
            Image(systemName: mgr.isRunning ? "bolt.circle.fill" : "bolt.circle")
        }
        .menuBarExtraStyle(.window)
    }
}
