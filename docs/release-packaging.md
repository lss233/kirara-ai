# Kirara AI 发布与升级验证

## 发版前：只构建，不发布

- 向 `master` 提交 PR，检查 **Docker release image** 的 Linux amd64、arm64 两项和 **Windows Quickstart**。也可手动运行这两项做预演。PR 和手动运行都不写 Docker Hub 或 GitHub Release。构建会重新解析依赖，启动检查用于拦截能装包但不能运行的版本。
- Windows 下载该次 Actions 的 ZIP 并解压，运行 `启动.cmd`，确认 WebUI、FFmpeg 和 FFprobe 可用。CI 对实际 ZIP 执行启动检查。Docker CI 通过容器默认入口启动并检查 WebUI、媒体工具与持久化目录。
- CI 使用已有配置和保留文件作升级冒烟检查。正式发版前，另用上一发行版的脱敏 `data` 副本验证真实升级（不要复用生产目录），确认工作流及配置仍可读取。
- 核对 `pyproject.toml` 中的包版本符合拟发布版本。旧的 v3.2.1 标签对应的包元数据仍写着 `3.3.0a2`，不能仅用 UI 版本号判断是否包含修复。

## 发布后：验证两个下载入口再写入升级说明

1. 从包含修复的提交创建新版本标签 `vX.Y.Z`，不要移动历史标签。标签推送在两个平台的冒烟检查通过后发布版本化镜像 `lss233/kirara-agent-framework:vX.Y.Z`；不会改写 `latest`。
2. 在 GitHub 发布该标签的 Release。Windows 工作流把测试通过的 `quickstart-windows-kirara-ai-amd64.zip` 附加到该 Release，不覆盖已存在的文件。
3. 等两个发布任务完成。确认公开 Docker Hub 上的版本化标签包含 Linux amd64 和 arm64，且镜像的 `org.opencontainers.image.revision` 是发布提交。确认 Release 的 Assets 里有 Windows ZIP，并在干净的 Windows 环境用它验证升级。
4. 确认后再在 Release 中写入实际镜像标签和 ZIP 下载链接。Docker 用户先将 Compose 的 `image` 改为已验证的版本化标签，再拉取和重建；Windows 用户先备份 `data`，解压新版并迁移该目录。不要把源码压缩包写成 Windows 快速启动包，也不要承诺一次普通的 Compose pull 会更新仍指向旧标签的安装。

历史 v3.2.1 发布未生成 Windows ZIP；当时的 Docker 标签发布也失败。仅合并打包修复不会为历史标签生成新产物。发布并验证新的产物后，再更新历史发布页的升级说明。
