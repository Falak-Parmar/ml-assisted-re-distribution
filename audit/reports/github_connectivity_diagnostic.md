# GitHub Connectivity Diagnostic Report

**Diagnostic date:** 2026-12-14 11:38 +05:30  
**Repository:** `D:\projects\DAU_projects\sem3\ml-assisted-re-distribution(Falak)\`  
**Branch / Commit:** `iter-redf-v2` (`af6da60b33e7ed816ab6e64938726a93875deff9`)

---

## 1. Command Results (Verified Evidence)

| Check | Command | Outcome / Output |
|---|---|---|
| **1. Basic TCP/HTTPS port 443** | `Test-NetConnection github.com -Port 443` | **`TcpTestSucceeded : True`** (`RemoteAddress: 135.235.149.144`, `InterfaceAlias: Wi-Fi`, `SourceAddress: 10.200.11.117`) |
| **2. GitHub HTTPS response** | `curl.exe -I https://github.com` | **Failed (exit 35):** `curl: (35) Recv failure: Connection was reset` |
| **3. Repository accessibility** | `git ls-remote https://github.com/Falak-Parmar/ml-assisted-re-distribution.git` | **Succeeded (exit 0):** Returned all 6 refs; `refs/heads/iter-redf-v2` = `af6da60b33e7ed816ab6e64938726a93875deff9` |
| **4. Git proxy / HTTP config** | `git config --show-origin --get-regexp "http.proxy\|https.proxy\|http.version"` | **None found (exit 1):** No Git-specific proxy or `http.version` setting configured |
| **5. Retry `git fetch origin`** | `git fetch origin` | **Failed (exit 128):** `fatal: unable to access 'https://github.com/Falak-Parmar/ml-assisted-re-distribution.git/': Recv failure: Connection was reset` |

### Exact `git ls-remote` Output Returned
```text
a335d14378cda2c0aa5e7191bb52363f6f6d1aea	HEAD
97a5e974c2b9b3a5577b2cbd19169952f4449ad2	refs/heads/aditya
0d6a1502ccb226dac6eb73bcb1f54da759982d61	refs/heads/fig2-reconstruction
61508fc671e1990ab9626a0cabbfb9735abbda13	refs/heads/iter-redf
af6da60b33e7ed816ab6e64938726a93875deff9	refs/heads/iter-redf-v2
a335d14378cda2c0aa5e7191bb52363f6f6d1aea	refs/heads/master
```

---

## 2. Assessment (Evidence vs. Inference)

### Verified Facts
1. **Basic TCP connectivity to `github.com:443` works** (`TcpTestSucceeded : True`).
2. **GitHub did not respond cleanly to `curl.exe -I https://github.com`:** `curl` exited with code `35` (`CURLE_SSL_CONNECT_ERROR`: `Recv failure: Connection was reset`), indicating the TCP connection was reset during TLS negotiation/response.
3. **The repository is accessible intermittently / for `ls-remote`:** `git ls-remote` succeeded (`exit 0`) and confirmed `refs/heads/iter-redf-v2` on GitHub is **`af6da60b33e7ed816ab6e64938726a93875deff9`**, which **matches** local `HEAD`.
4. **No Git-specific proxy or `http.version` configuration exists.**
5. **`git fetch origin` failed again** with exit code `128` (`Recv failure: Connection was reset`).

### Most Likely Cause (Inference / Speculation)
- **Intermittent TLS connection reset by an intermediate network device or unstable Wi-Fi path** (rather than an invalid repo URL, missing auth, or Git proxy misconfiguration):
  - `Test-NetConnection` proves TCP port 443 is reachable, and `git ls-remote` proves the repository exists and is readable.
  - Both `curl.exe` (exit `35`, TLS connect error) and `git fetch origin` (exit `128`, `Recv failure: Connection was reset`) fail with mid-handshake/mid-stream TCP `RST` packets, which is characteristic of a campus/corporate firewall/DPI/TLS-inspection middlebox or transient network instability on `Wi-Fi` (`10.200.11.117`).
  - **Unknown:** Whether the reset is caused by a network firewall/DPI rule, ISP/campus routing, or GitHub's edge (`135.235.149.144`) cannot be determined from client-side output alone without packet capture or testing on another network.
