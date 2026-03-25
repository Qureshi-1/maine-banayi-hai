FROM debian:bookworm-slim AS build

RUN apt-get update \
    && apt-get install -y --no-install-recommends \
        build-essential \
        ca-certificates \
        pkg-config \
        libjpeg-turbo-dev \
        golang \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app
COPY . .

RUN g++ -O3 -std=c++17 -fPIC -c core/imagelib.cpp -o core/imagelib.o \
    && ar rcs core/libimagecore.a core/imagelib.o

ENV CGO_ENABLED=1
RUN go build -ldflags="-s -w" -o /out/media-engine .

FROM gcr.io/distroless/cc-debian12 AS runtime

COPY --from=build /out/media-engine /media-engine
COPY --from=build /usr/lib/x86_64-linux-gnu/libturbojpeg.so.* /usr/lib/x86_64-linux-gnu/

EXPOSE 8080
ENTRYPOINT ["/media-engine"]