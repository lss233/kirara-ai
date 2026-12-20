# 第一阶段：构建wheel包
FROM python:3.11-slim-bookworm AS builder

WORKDIR /build
COPY . .
RUN python -m pip install build && \
    python -m build

# 第二阶段：运行环境
FROM python:3.11-slim-bookworm

ENV DEBIAN_FRONTEND=noninteractive

# 复制字体文件
COPY ./data/fonts/sarasa-mono-sc-regular.ttf /usr/share/fonts/

# 安装系统依赖
RUN apt-get -yqq update && \
    apt-get -yqq install --no-install-recommends \
        wkhtmltopdf \
        ffmpeg \
        curl \
        libmagic1 && \
    apt-get -yq clean && \
    apt-get -yq purge --auto-remove -o APT::AutoRemove::RecommendsImportant=false && \
    rm -rf /var/lib/apt/lists/*

# 创建应用目录
WORKDIR /app

# 复制第一阶段构建的wheel包并安装
COPY --from=builder /build/dist/*.whl /app/

# Use the same published WebUI version as the Windows Quickstart.
ARG WEBUI_VERSION=0.1.0
RUN curl -fsSL "https://registry.npmjs.org/kirara-ai-webui/-/kirara-ai-webui-${WEBUI_VERSION}.tgz" -o webui.tgz && \
    mkdir -p /tmp/webui /app/web && \
    tar -xzf webui.tgz -C /tmp/webui && \
    cp -r /tmp/webui/package/dist/. /app/web/ && \
    test -s /app/web/index.html && \
    rm -rf /tmp/webui webui.tgz && \
    pip install --no-cache-dir *.whl && \
    rm *.whl

# 移除不再需要的包
RUN apt-get -yqq remove --purge curl

# 复制应用代码
COPY ./docker/start.sh /app/docker/
COPY ./data /tmp/data
EXPOSE 8080

CMD ["/bin/bash", "/app/docker/start.sh"]
