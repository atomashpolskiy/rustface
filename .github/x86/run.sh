#!/bin/bash
# Temporary: compares the time of version 0.2.0, an earlier commit and this one.
# Usage: run.sh <earlier commit> "<target-cpus>" [rounds]
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd); work=${WORK:-$(mktemp -d)}; all=$(getconf _NPROCESSORS_ONLN)
for v in "old v0.2.0" "before $1" "now HEAD"; do
    set -- "$1" "$2" "${3:-3}" $v
    mkdir -p "$work/$4/lib" "$work/$4/app/src"
    git -C "$root" archive "$5" | tar x -C "$work/$4/lib"
    printf '[package]\nname="app"\nversion="0.1.0"\nedition="2024"\n[dependencies]\nrustface={path="../lib"}\nimage={version="0.25",default-features=false,features=["jpeg","png"]}\n[workspace]\n' > "$work/$4/app/Cargo.toml"
    cp "$root/.github/x86/main.rs" "$work/$4/app/src"
    cp "$root/.github/x86/$([ "$4" = old ] && echo old || echo new).rs" "$work/$4/app/src/version.rs"
    for cpu in $2; do
        (cd "$work/$4/app" && RUSTFLAGS="-C target-cpu=$cpu" cargo build -q --release --target-dir "target-$cpu")
    done
done
export MODEL=$work/old/lib/model/seeta_fd_frontal_v1.0.bin
images=$root/assets/test
for _ in $(seq "${3:-3}"); do
    for c in "scientists.jpg 640 480" "sts107.png 0 0" "scientists.jpg 0 0" "scientists.jpg 4000 3000"; do
        for threads in 1 "$all"; do for cpu in $2; do for v in "old 40" "before 0" "now 0" "before 40" "now 40"; do
            set -- "$1" "$2" "${3:-3}" $v
            echo "$(echo "$c" | tr ' ' _)_t$threads $cpu $4-min$5 $(RAYON_NUM_THREADS=$threads "$work/$4/app/target-$cpu/release/app" "$images/${c%% *}" ${c#* } "$threads" "$5")"
        done; done; done
    done
done | awk '{r=$1" "$2; if(!(r in s)){s[r]; o[++n]=r} if(!($3 in t)){t[$3]; q[++m]=$3} if(!((r,$3) in b)||$4<b[r,$3])b[r,$3]=$4}
END{printf "%-42s","table";for(j=1;j<=m;j++)printf "%14s",q[j];print "";for(i=1;i<=n;i++){printf "%-42s",o[i];for(j=1;j<=m;j++)printf "%14.2f",b[o[i],q[j]];print ""}}'
