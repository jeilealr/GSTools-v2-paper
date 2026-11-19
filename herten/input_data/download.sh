#!/usr/bin/env bash
# Download the Herten aquifer analog data (Bayer et al. 2015, PANGAEA, doi:10.1594/PANGAEA.844167,
# CC BY 3.0), unzip the two folders used here and verify their checksums.
set -eo pipefail
here=$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)
url="https://store.pangaea.de/Publications/Bayer_et_al_2015/Herten-analog.zip"
zip="$here/Herten-analog.zip"
cd "$here"
if [[ ! -f "$zip" ]]; then
  echo "Downloading $url (about 250 MB)"
  curl -fL --retry 3 -o "$zip.part" "$url"
  mv "$zip.part" "$zip"
fi
# Only the unconditional realizations and sim-big are needed (about 2 GB unzipped).
unzip -nq "$zip" 'Herten-analog/sim-unc_320x200x140/*' 'Herten-analog/sim-big_1000x1000x140/*'
cd Herten-analog && sha256sum -c --quiet ../Herten-analog.sha256 && echo "checksums OK"
