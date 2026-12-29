class Glimmer15Blood < Formula
  desc "Native Blood + Apple Metal 4 inference engine for Muse Glimmer 1.5 30B (16/24/32/128 GB Macs)"
  homepage "https://github.com/ricfulop/Glimmer15-Blood"
  url "https://github.com/ricfulop/Glimmer15-Blood.git", branch: "main"
  version "1.1.0"
  license "Apache-2.0"

  depends_on :macos
  depends_on arch: :arm64

  def install
    (libexec/"bin").install "bin/blood_cpp"
    (libexec/"scripts").install Dir["scripts/*"]
    libexec.install "SHA256SUMS", "REPORT.md"

    chmod 0755, libexec/"bin/blood_cpp"
    chmod 0755, Dir[libexec/"scripts/*.sh"]
    chmod 0755, libexec/"scripts/glimmer15-blood"
    chmod 0755, libexec/"scripts/verify_live.py"

    bin.install_symlink libexec/"scripts/glimmer15-blood" => "glimmer15-blood"
    bin.install_symlink libexec/"bin/blood_cpp" => "blood_cpp"
  end

  service do
    run [opt_bin/"glimmer15-blood", "start", "--ollama"]
    keep_alive true
    working_dir HOMEBREW_PREFIX
    log_path var/"log/glimmer15-blood.log"
    error_log_path var/"log/glimmer15-blood.log"
    environment_variables PATH: std_service_path_env
  end

  def caveats
    <<~EOS
      Glimmer15-Blood auto-detects your Mac's unified memory and downloads the optimal quant:
        • 16 GB Mac  -> UD-IQ2_XXS (10.00 GiB, prefill_chunk=128 -> ~10.24 GiB < 10.67 GiB limit)
        • 24 GB Mac  -> UD-Q2_K_XL + DFlash-2 + Vision + 4-client batching
        • 32 GB+ Mac -> UD-Q2_K_XL + DFlash-2 + Vision + 8-client batching (64K–256K context)

      Quickstart (downloads weights & starts OpenAI + Ollama-compatible server):
        glimmer15-blood up --ollama

      Or run as a background macOS service:
        glimmer15-blood install
        brew services start glimmer15-blood

      Auto-configure OpenCode:
        glimmer15-blood setup-opencode
    EOS
  end

  test do
    assert_match "shaders ok", shell_output("#{bin}/blood_cpp selfcheck")
  end
end
