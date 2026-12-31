#!/bin/bash
# Temporary: compares the time of versions 0.1.7 and 0.2.0 with that of the current commit.
# Usage: run.sh "<target-cpus>" [rounds]
set -euo pipefail
root=$(cd "$(dirname "$0")/../.." && pwd); work=${WORK:-$(mktemp -d)}; all=$(getconf _NPROCESSORS_ONLN)
cpus=$1; rounds=${2:-3}
for v in "older v0.1.7" "old v0.2.0" "new HEAD"; do
    set -- $v
    mkdir -p "$work/$1/lib" "$work/$1/app/src"
    git -C "$root" archive "$2" | tar x -C "$work/$1/lib"
    printf '[package]\nname="app"\nversion="0.1.0"\nedition="2024"\n[dependencies]\nrustface={path="../lib"}\nimage={version="0.25",default-features=false,features=["jpeg","png"]}\n[workspace]\n' > "$work/$1/app/Cargo.toml"
    cp "$root/.github/x86/main.rs" "$work/$1/app/src"
    cp "$root/.github/x86/$1.rs" "$work/$1/app/src/version.rs"
    for cpu in $cpus; do
        (cd "$work/$1/app" && RUSTFLAGS="-C target-cpu=$cpu" cargo build -q --release --target-dir "target-$cpu")
    done
done
export MODEL=$work/old/lib/model/seeta_fd_frontal_v1.0.bin
images=$root/assets/test
for _ in $(seq "$rounds"); do
    for c in "scientists.jpg 640 480" "sts107.png 0 0" "scientists.jpg 0 0" "scientists.jpg 4000 3000"; do
        for threads in 1 "$all"; do for cpu in $cpus; do for v in "older 40" "old 40" "new 0" "new 40"; do
            set -- $v
            echo "$(echo "$c" | tr ' ' _)_t$threads $cpu $1-min$2 $(RAYON_NUM_THREADS=$threads "$work/$1/app/target-$cpu/release/app" "$images/${c%% *}" ${c#* } "$threads" "$2")"
        done; done; done
    done
done | awk '{r=$1" "$2; if(!(r in s)){s[r]; o[++n]=r} if(!($3 in t)){t[$3]; q[++m]=$3} if(!((r,$3) in b)||$4<b[r,$3])b[r,$3]=$4}
END{printf "%-42s","table";for(j=1;j<=m;j++)printf "%14s",q[j];print "";for(i=1;i<=n;i++){printf "%-42s",o[i];for(j=1;j<=m;j++)printf "%14.2f",b[o[i],q[j]];print ""}}'
