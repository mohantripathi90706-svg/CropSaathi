FROM node:22-bookworm-slim AS deps
WORKDIR /app
COPY package.json package-lock.json ./
RUN npm ci --ignore-scripts --no-audit --no-fund
FROM python:3.12-slim AS build
WORKDIR /app
COPY --from=deps /app/node_modules node_modules
COPY configs configs
COPY data/labels.json data/labels.json
COPY scripts/build_web.py scripts/build_web.py
COPY mlops/model.json mlops/model.json
COPY web web
RUN python -m scripts.build_web
FROM nginxinc/nginx-unprivileged:stable-alpine
COPY --from=build /app/dist/ /usr/share/nginx/html/
COPY mlops/nginx.conf /etc/nginx/conf.d/default.conf
EXPOSE 8080
HEALTHCHECK --interval=30s --timeout=5s CMD wget -q -O /dev/null http://127.0.0.1:8080/release.json || exit 1
