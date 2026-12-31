#!/bin/bash
# Temporary: compares variants of the code for several CPU levels and build settings, using a single thread.
# Usage: run.sh "<variants>" "<target-cpus>" "<settings>" [rounds]
set -eu
root=$(cd "$(dirname "$0")/../.." && pwd); work=${WORK:-$(mktemp -d)}; mkdir -p "$work"
python3 - "$root" "$work/image.raw" <<'P'
import sys
from PIL import Image
image = Image.open(sys.argv[1] + "/assets/test/scientists.jpg").convert("RGB").crop((0, 0, 640, 480))
open(sys.argv[2], "wb").write(image.tobytes())
P
build() { # variant cpu setting
    local name=$1_$2_$3 d=$work/b_$1_$2_$3 profile
    mkdir -p "$d/lib" "$d/app/src"
    cp -R "$root/src" "$root/model" "$root/README.md" "$d/lib"
    python3 "$root/.github/x86/variant.py" "$d/lib/src/network.rs" "$1"
    printf '[package]\nname="rustface"\nversion="0.2.0"\nedition="2024"\n[features]\nrayon=[]\n' > "$d/lib/Cargo.toml"
    case $3 in lto) profile='lto=true';; default) profile='';; unit1) profile='codegen-units=1';; esac
    printf '[package]\nname="app"\nversion="0.1.0"\nedition="2024"\n[dependencies]\nrustface={path="../lib"}\n[profile.release]\n%s\n[workspace]\n' "$profile" > "$d/app/Cargo.toml"
    cp "$root/.github/x86/main.rs" "$d/app/src"
    (cd "$d/app" && RUSTFLAGS="-C target-cpu=$2" cargo build -q --release --offline)
    cp "$d/app/target/release/app" "$work/$name"
}
export -f build; export root work
names=()
for v in $1; do for c in $2; do for s in $3; do names+=("$v $c $s"); done; done; done
printf '%s\n' "${names[@]}" | xargs -P "$(getconf _NPROCESSORS_ONLN)" -L 1 bash -euc 'build "$@"' _
for _ in $(seq "${4:-5}"); do
    for n in "${names[@]}"; do echo "$n $("$work/${n// /_}" "$work/image.raw" 640 480 8)"; done
done | awk '{k=$1; c=$2" "$3; if(!((k,c) in t)||$4<t[k,c])t[k,c]=$4; r[$5]++; if(!(k in ks)){ks[k]; ko[++n]=k} if(!(c in cs)){cs[c]; co[++m]=c}}
END{printf "%-14s","ms";for(j=1;j<=m;j++)printf " %18s",co[j];print "";for(i=1;i<=n;i++){printf "%-14s",ko[i];for(j=1;j<=m;j++)printf " %18.2f",t[ko[i],co[j]];print ""};printf "results:";for(x in r)printf " %s (%d)",x,r[x];print ""}'
