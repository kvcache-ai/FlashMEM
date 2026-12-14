#!/usr/bin/env bash
# Prepare a dedicated FlashMEM runtime from the Python subtree of SGLang.
set -euo pipefail
root=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
revision=d2b3c7fb14d97d744b8df198ef45c767237720f6
dest=${1:-"$root/../build/sglang"}

if [[ -e "$dest" ]]; then
    echo "Use a new directory for the runtime. Already exists: $dest" >&2
    exit 1
fi

git init -q "$dest"
cd -- "$dest"
git remote add origin https://github.com/sgl-project/sglang.git
git config remote.origin.promisor true
git config remote.origin.partialclonefilter blob:none
git sparse-checkout init --cone
git sparse-checkout set python
git fetch --no-tags --depth=1 --filter=blob:none origin "$revision"
git checkout --detach "$revision"
git apply --check --whitespace=error "$root/sglang.patch"
git apply --whitespace=error "$root/sglang.patch"
while IFS= read -r -d '' source_file; do
    target="python/sglang/srt/${source_file#"$root/sglang/"}"
    cp "$source_file" "$target"
done < <(find "$root/sglang" -type f -name '*.py' -print0)
cp LICENSE README.md python/
echo "FlashMEM runtime ready in $PWD/python"
