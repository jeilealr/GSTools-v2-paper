#!/usr/bin/env bash
# Download the published Roussillon archive (Dall'Alba et al. 2020, doi:10.5281/zenodo.4110278)
# into this folder and verify its MD5. The file is used unmodified.
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
file="$here/roussillon_mps_2020_dallalba.zip"
url="https://zenodo.org/records/4110278/files/roussillon_mps_2020_dallalba.zip?download=1"
md5=4d598a59c64bf5eb28362987dceba432

if [[ ! -f "$file" ]]; then
  echo "Downloading $url (131 MiB)"
  curl -fL --retry 3 -o "$file.part" "$url"
  mv "$file.part" "$file"
fi
echo "$md5  $file" | md5sum -c -
