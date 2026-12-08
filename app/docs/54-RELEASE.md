# 54 · 发版流程（checklist）

> 本文是**照着做就能发出去**的清单。之前这套知识只散在三个文件的头部注释里：
> `app/tools/bump_version.py`（版本号规则）、`app/tools/make_release_zip.py`（打包范围）、
> `app/server/backend_update.py`（更新机制）。发一次版要读三处拼起来，容易漏。

---

## 版本号规则

```
4.1-<MMDD>-b<N>

4.1-1208-b0     12 月 8 日发的第 1 个版本
4.1-1208-b1     同一天第 2 个
```

- **b 号永远带、从 0 起**（以前「当天第一版不带后缀」导致历史 tag 全乱）
- `MMDD` 固定四位，所以**字符串序 = 时间序**，更新检查直接比元组
- 换了一天就自动从 `b0` 重新数
- 关于页显示成 `v4.1 · 12-08`（多版再加 `B1`）

---

# 发版步骤

## 0. 前置检查

```powershell
cd D:\MyProject\DeepFaceLab-PyTorch-4.1
git status --short          # 要干净
git log --oneline -1
```

## 1. 写版本号

```powershell
python app/tools/bump_version.py --dry-run      # 先看会写成什么
python app/tools/bump_version.py                # 真写
python app/tools/bump_version.py --build 2      # 指定 b 号
```

它会读 git log 里当天的 `release:` 提交数 + 同 MMDD 的 tag 数来推 b 号，
有自愈：手工传歪过的历史（比如 b70）下次会归位。

## 2. 提交（标题必须是 `release: ` 开头）

```powershell
$v = (Get-Content version.txt -Encoding UTF8 | Select-Object -First 1).Trim()
git add version.txt
git commit -m ("release: " + $v)
```

> ⚠️ 标题**必须以 `release: 4.1-` 开头且行首不能有 BOM**。
> `bump_version.py` 靠数这种提交推 b 号，标题写歪了编号就退一格，而且没人会发现。
> 它内部已经 strip 过 BOM 了，但别自己手敲。

## 3. 打 tag 并推送

```powershell
git tag ("v" + $v)                                   # tag 带 v 前缀

$env:HTTP_PROXY="http://127.0.0.1:26561"
$env:HTTPS_PROXY="http://127.0.0.1:26561"
git -c http.proxy=$env:HTTP_PROXY -c https.proxy=$env:HTTPS_PROXY push origin master
git -c http.proxy=$env:HTTP_PROXY -c https.proxy=$env:HTTPS_PROXY push origin ("v" + $v)
```

**代理必须开着**（Watt Toolkit / Steam++，默认 `127.0.0.1:26561`）。
只推当前 tag，不要 `--tags`（本地有 130 个历史 tag）。

## 4. 打 code 包

```powershell
python app/tools/make_release_zip.py
# 产出 dist/deepfacelab-4.1-code.zip  （约 3 MB，800 个文件）
```

只收代码与文档文本：`app`、`desktop`、`tools`、`version.txt`、README、LICENSE。
**排除**：`workspace`、`runtime`、`~16 MB 的 app/docs`、`app/web/fonts`（4.7 MB 字体）、
`app/tools/{accept,bench,shots,audit}`、所有 `.pth/.onnx/.engine/.mp4/.jpg`。

## 5. 建 Release 并标记 latest

### 关键：`prerelease` 必须是 `false`

GitHub 的 `latest` 角标 = **最新一个 `prerelease=false` 且 `draft=false` 的 release**。
勾了 pre-release 就不会被 `/releases/latest` 命中，自动更新直接失效。

### 取 token（本机没有 GITHUB_TOKEN 就走这条）

```powershell
$cred = "protocol=https`nhost=github.com`n`n" | git credential fill
$tok = ($cred | Where-Object { $_ -match "^password=" }) -replace "^password=",""
```

git 能推送 = 凭据管理器里有 token，直接从里面取，不用问用户要。

### 建 release + 传 asset

```powershell
$repo = "CaijiPlayer258/DeepFaceLab-PyTorch"
$body = @{
  tag_name   = "v" + $v
  name       = $v                       # name 不带 v，和 tag_name 不同
  body       = "（改动摘要）"
  draft      = $false
  prerelease = $false                   # ★ 决定是不是 latest
} | ConvertTo-Json -Depth 5
$body | Out-File _rel.json -Encoding utf8

$res = curl.exe -sS --ssl-no-revoke --proxy http://127.0.0.1:26561 `
  -X POST -H ("Authorization: Bearer " + $tok) `
  -H "Accept: application/vnd.github+json" -H "Content-Type: application/json" `
  --data-binary "@_rel.json" `
  ("https://api.github.com/repos/" + $repo + "/releases")
$j = $res | ConvertFrom-Json

curl.exe -sS --ssl-no-revoke --proxy http://127.0.0.1:26561 `
  -X POST -H ("Authorization: Bearer " + $tok) -H "Content-Type: application/zip" `
  --data-binary "@dist/deepfacelab-4.1-code.zip" `
  ("https://uploads.github.com/repos/" + $repo + "/releases/" + $j.id +
   "/assets?name=deepfacelab-4.1-code.zip")
Remove-Item _rel.json
```

> asset 名**必须含 `code`**：`backend_update.py` 优先取「release 资产里名字含 code 的 zip」，
> 没有才退回源码 zipball。

## 6. 验证（三步都要过）

```powershell
# ① latest 指向新 tag
curl.exe -sS --ssl-no-revoke --proxy http://127.0.0.1:26561 `
  ("https://api.github.com/repos/" + $repo + "/releases/latest") | ConvertFrom-Json |
  Select-Object tag_name, prerelease, draft

# ② 远端 version.txt 是新版本号（自动更新的比对基准）
curl.exe -sS --ssl-no-revoke --proxy http://127.0.0.1:26561 `
  "https://raw.githubusercontent.com/CaijiPlayer258/DeepFaceLab-PyTorch/master/version.txt"

# ③ 本地三件事自洽
python app/tools/bump_version.py --verify
```

**三条都过才算发完。** 少任何一条，用户点「检查更新」都不会有新版本。

---

## 这台机器上的两个坑

### ① `curl` 必须加 `--ssl-no-revoke`

```
curl: (35) schannel: next InitializeSecurityContext failed:
      CRYPT_E_NO_REVOCATION_CHECK (0x80092012)
```

走代理时 schannel 做不了证书吊销检查，加这个参数跳过。

### ② 没有 `GITHUB_TOKEN` 环境变量

但 git 推送可用 → 凭据在 Windows 凭据管理器里 → 用 `git credential fill` 取。
**别去问用户要 token**，那是多余的。

---

## 自动更新是怎么判断的（`backend_update.py`）

```
GET /releases/latest        → 拿 tag_name
比对 version.txt 首行      → 不同就是有新版
下载 名字含 code 的 zip     → 没有则退回源码 zipball
解包到临时目录 → 只覆盖 UPDATE_PATHS = ("app", "desktop", "tools", "version.txt")
跳过 KEEP_NAMES = workspace / runtime / models / node_modules / .git / .venv
跳过 KEEP_SUFFIX = .pth .dfm .onnx .engine .mp4 .jpg .png
覆盖前把旧代码改名备份，失败回滚
```

**所以发版时只要保证：latest 指向新 tag、zip 里有 app/ 和 version.txt。**
用户的数据和模型永远不会被动到。
