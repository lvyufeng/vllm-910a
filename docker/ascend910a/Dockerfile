# Use only a verified ./install.sh bundle as the build context.
# The operator supplies the CANN, torch-npu and Python dependency image.
ARG BASE_IMAGE
FROM ${BASE_IMAGE}
ARG FORK_RELEASE
LABEL org.opencontainers.image.title="vllm-910a" \
      org.opencontainers.image.version="${FORK_RELEASE}"
WORKDIR /opt/vllm-910a
COPY . /opt/vllm-910a/
ENV PYTHONDONTWRITEBYTECODE=1 TORCH_DEVICE_BACKEND_AUTOLOAD=0
RUN test "$(tr -d '\n' < VERSION)" = "$FORK_RELEASE" && \
    ./run.sh tools/check_environment.py --metadata-only && \
    ./launcher.sh --validate-profiles
ENTRYPOINT ["/opt/vllm-910a/launcher.sh"]
CMD ["--help"]
