# syntax=docker/dockerfile:1
# Thin retail heatmap app image on vb-base-jetson (no vendor libs or OpenCV; pin BASE by digest).
ARG BASE=vb-base-jetson:rel
FROM ${BASE}

ARG BASE_REPO=Seeed-Solution/retail-vision
ARG BUILD_RECORD=
ARG BASE_COMMIT=
ARG BASE_IMAGE_DIGEST=

LABEL org.seeed.vb.app="retail" \
      org.seeed.vb.base_repo="${BASE_REPO}" \
      org.seeed.vb.build_record="${BUILD_RECORD}" \
      org.seeed.vb.base_commit="${BASE_COMMIT}" \
      org.seeed.vb.base_image_digest="${BASE_IMAGE_DIGEST}"

COPY core-py/retail_core /app/retail_core
WORKDIR /app
ENV PYTHONPATH=/opt/vb/py:/app
ENTRYPOINT ["python3", "-m", "vision_base.main"]
