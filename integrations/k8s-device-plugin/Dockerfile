# Multi-stage OCI container build for open-vgpu Kubernetes components:
#   - target=interposer : minimal libopenvgpu.so interposer distribution image
#   - target=dra-driver : Kubernetes 1.32+ DRA ResourceSlice/DeviceClass & metrics driver
#   - target=k8s-plugin : default full K8s Device Plugin + Webhook + DRA + libopenvgpu.so
ARG VERSION=0.3.2
ARG REVISION=dev

FROM gcc:13-bookworm AS shim-builder
WORKDIR /src
COPY shim/ shim/
RUN sh shim/build.sh /out

FROM golang:1.26-bookworm AS go-builder
ENV GOTOOLCHAIN=auto
WORKDIR /src
COPY integrations/k8s-device-plugin/go.mod integrations/k8s-device-plugin/go.sum ./
RUN go mod download
COPY integrations/k8s-device-plugin/ .
RUN CGO_ENABLED=0 GOOS=linux go build -trimpath -ldflags="-s -w" -o /out/open-vgpu-k8s-plugin ./cmd/open-vgpu-k8s-plugin

# Lightweight C11 CUDA/NVML interposer image (for initContainers & air-gapped node staging)
FROM debian:bookworm-slim AS interposer
ARG VERSION=0.3.2
ARG REVISION=dev
LABEL org.opencontainers.image.title="open-vgpu-interposer" \
      org.opencontainers.image.description="Zero-CUDA-header C11 VRAM virtualization interposer (libopenvgpu.so)" \
      org.opencontainers.image.source="https://github.com/nodus-compute/open-vgpu" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"
RUN mkdir -p /opt/open-vgpu/lib
COPY --from=shim-builder /out/libopenvgpu.so /opt/open-vgpu/lib/libopenvgpu.so
ENTRYPOINT ["/bin/sh", "-ec", "install -m 0755 /opt/open-vgpu/lib/libopenvgpu.so /host-open-vgpu-lib/libopenvgpu.so.tmp && mv -f /host-open-vgpu-lib/libopenvgpu.so.tmp /host-open-vgpu-lib/libopenvgpu.so"]

# Kubernetes 1.32+ Dynamic Resource Allocation (DRA) driver image
FROM debian:bookworm-slim AS dra-driver
ARG VERSION=0.3.2
ARG REVISION=dev
LABEL org.opencontainers.image.title="open-vgpu-dra-driver" \
      org.opencontainers.image.description="Kubernetes 1.32+ DRA ResourceSlice/DeviceClass driver for open-vgpu" \
      org.opencontainers.image.source="https://github.com/nodus-compute/open-vgpu" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=utility
RUN mkdir -p /opt/open-vgpu/lib /etc/cdi
COPY --from=shim-builder /out/libopenvgpu.so /opt/open-vgpu/lib/libopenvgpu.so
COPY --from=go-builder /out/open-vgpu-k8s-plugin /usr/local/bin/open-vgpu-k8s-plugin
ENTRYPOINT ["/usr/local/bin/open-vgpu-k8s-plugin"]
CMD ["--metrics-addr=:9402", "--shim-path=/opt/open-vgpu/lib/libopenvgpu.so"]

# Default production image: K8s Device Plugin + Mutating Webhook + DRA + Prometheus/WebUI + libopenvgpu.so
FROM debian:bookworm-slim AS k8s-plugin
ARG VERSION=0.3.2
ARG REVISION=dev
LABEL org.opencontainers.image.title="open-vgpu-k8s-plugin" \
      org.opencontainers.image.description="Production Kubernetes Device Plugin, Mutating Webhook, DRA driver & C11 interposer for open-vgpu" \
      org.opencontainers.image.source="https://github.com/nodus-compute/open-vgpu" \
      org.opencontainers.image.licenses="Apache-2.0" \
      org.opencontainers.image.version="${VERSION}" \
      org.opencontainers.image.revision="${REVISION}"
# The NVIDIA runtime only injects nvidia-smi into containers that ask for a GPU.
ENV NVIDIA_VISIBLE_DEVICES=all
ENV NVIDIA_DRIVER_CAPABILITIES=utility
RUN mkdir -p /opt/open-vgpu/lib /etc/cdi
COPY --from=shim-builder /out/libopenvgpu.so /opt/open-vgpu/lib/libopenvgpu.so
COPY --from=go-builder /out/open-vgpu-k8s-plugin /usr/local/bin/open-vgpu-k8s-plugin
ENTRYPOINT ["/usr/local/bin/open-vgpu-k8s-plugin"]
