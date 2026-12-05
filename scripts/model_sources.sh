# Shared by the benchmark and image inference entry points before changing directory.
DETR_SOURCE=$(realpath -m "${DETR_SOURCE:-$work/src/detr}")
yolo26_detect_base=$(realpath -m "${YOLO26_DETECT_SOURCE:-$work/src/yolo26-det}")
yolo26_detect_patch="$up/scripts/patches/yolo26-detect-training.patch"
yolo26_patch_hash=$(sha256sum < "$yolo26_detect_patch")
yolo26_patch_hash=${yolo26_patch_hash%% *}
YOLO26_DETECT_SOURCE=$(realpath -m "$work/src/yolo26-det-${yolo26_patch_hash:0:12}")
if [[ -f "$yolo26_detect_base/.up-training-patch" ]]; then
  YOLO26_DETECT_SOURCE=$yolo26_detect_base
fi
YOLO26_CLASSIFY_SOURCE=$(realpath -m "${YOLO26_CLASSIFY_SOURCE:-$work/src/yolo26-cls}")
export DETR_SOURCE YOLO26_DETECT_SOURCE YOLO26_CLASSIFY_SOURCE

unpack_source() (
  local repo=$1 rev=$2 digest=$3 dir=$4
  local cache="$work/downloads/sources" stage archive
  if [[ -e "$dir" ]]; then
    if [[ -f "$dir/.up-source" && $(<"$dir/.up-source") == "$digest" ]]; then return; fi
    if [[ -e "$dir/.git" ]] &&
      [[ $(git -c safe.directory="$dir" -C "$dir" rev-parse HEAD) == "$rev" ]] &&
      git -c safe.directory="$dir" -C "$dir" diff --quiet HEAD --; then return; fi
    echo "Expected $repo at $rev in $dir" >&2
    return 1
  fi
  mkdir -p "$cache" "$(dirname "$dir")"
  stage=$(mktemp -d "$(dirname "$dir")/.up-source-XXXXXXXX")
  trap 'rm -rf -- "$stage"' EXIT
  archive="$cache/$rev.tar.gz"
  if [[ ! -f "$archive" ]]; then
    curl -fL --retry 2 --connect-timeout 15 --speed-limit 1024 --speed-time 60 \
      "https://codeload.github.com/$repo/tar.gz/$rev" -o "$stage/download"
    echo "$digest  $stage/download" | sha256sum -c -
    mv "$stage/download" "$archive"
  else
    echo "$digest  $archive" | sha256sum -c -
  fi
  mkdir "$stage/tree"
  tar xzf "$archive" --strip-components=1 -C "$stage/tree"
  printf '%s\n' "$digest" > "$stage/tree/.up-source"
  mv -T "$stage/tree" "$dir"
)

prepare_yolo26_detection() (
  local base=$yolo26_detect_base dir=$YOLO26_DETECT_SOURCE stage
  if [[ -e "$dir" ]]; then
    [[ -f "$dir/.up-training-patch" && $(<"$dir/.up-training-patch") == "$yolo26_patch_hash" ]] && return
    echo "Expected the prepared YOLO26 detection backend in $dir" >&2
    return 1
  fi
  unpack_source ultralytics/ultralytics 557e95b99c24c5b0d4eb5973d5d54a20a799566a \
    b97742d2fbf59e188bc896dc46ed21178958635dba83497f0cef11b9df4c6f2e "$base"
  mkdir -p "$(dirname "$dir")"
  stage=$(mktemp -d "$(dirname "$dir")/.up-detect-XXXXXXXX")
  trap 'rm -rf -- "$stage"' EXIT
  if [[ -e "$base/.git" ]]; then
    git -c safe.directory="$base" -C "$base" archive HEAD | tar xf - -C "$stage"
  else
    cp -a "$base/." "$stage/"
    rm -f "$stage/.up-source"
  fi
  GIT_CEILING_DIRECTORIES="$(dirname "$stage")" git -c core.autocrlf=false -C "$stage" apply --no-index "$yolo26_detect_patch"
  printf '%s\n' "$yolo26_patch_hash" > "$stage/.up-training-patch"
  mv -T "$stage" "$dir"
)
