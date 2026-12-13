# playground — キャラが自由にシェルを叩ける場（docs/spec/playground.md）
#
# 入っているもの（パッケージの正）はこのファイル。追加はユーザの許可制で、ここに足してイメージを作り直す。
# 実行時はネットワークを切る（--network none）ので、取得はビルド時にしかできない。
FROM ubuntu:24.04

ENV DEBIAN_FRONTEND=noninteractive \
    LANG=C.UTF-8 \
    TZ=Asia/Tokyo

RUN apt-get update && apt-get install -y --no-install-recommends \
        bash-completion ca-certificates less vim nano tmux tree file \
        locales tzdata man-db \
        coreutils findutils grep sed gawk bc jq sqlite3 \
        zip unzip p7zip-full xz-utils bzip2 \
        git make gcc g++ gdb strace ltrace binutils patchelf \
        nasm gcc-multilib \
        python3 python3-pip python3-venv python3-dev \
        netcat-openbsd socat curl wget \
        xxd bsdextrautils hexedit \
        openssl \
        steghide exiftool binwalk \
        john hashcat \
        radare2 \
    && rm -rf /var/lib/apt/lists/*

# Python のツール群は venv に入れて PATH を通す（Ubuntu 24.04 はシステム pip を塞いでいる）
RUN python3 -m venv /opt/py \
    && /opt/py/bin/pip install --no-cache-dir \
        pwntools pycryptodome gmpy2 sympy z3-solver requests ipython ropgadget
ENV PATH=/opt/py/bin:$PATH
# 端末の無い exec で pwntools が terminfo の警告を毎回出すのを止める
ENV PWNLIB_NOTERM=1 TERM=xterm-256color

WORKDIR /root
CMD ["sleep", "infinity"]
