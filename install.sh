#!/usr/bin/env bash
# Takes a fresh clone to a built renderer: Homebrew packages, submodules, the Conda environment, then CMake. Safe to re-run.
set -euo pipefail

die() {
    echo "install.sh: $*" >&2
    exit 1
}

usage="usage: ./install.sh [--test] [--minimal]"
run_tests=false
fetch_assets=ON
for argument in "$@"; do
    case "${argument}" in
        --test) run_tests=true ;;
        --minimal) fetch_assets=OFF ;;
        -h | --help)
            echo "${usage}"
            exit 0
            ;;
        *) die "${usage}" ;;
    esac
done

packages=(
    cmake glfw glew glm imath openexr opencolorio embree open-image-denoise openvdb boost
    libpng libtiff jpeg-turbo freetype fmt robin-map cppcheck
)

cd "$(dirname "${BASH_SOURCE[0]}")"

[[ "${OSTYPE}" == darwin* ]] || die "only macOS is supported"
# A licence check also fails without Xcode or its command line tools, and its own message names which.
xcrun clang --version >/dev/null || die "Xcode is not ready: run 'xcode-select --install', or 'sudo xcodebuild -license accept'"
command -v brew >/dev/null || die "Homebrew is missing: see https://brew.sh"
command -v conda >/dev/null || die "Conda is missing: run 'brew install --cask miniconda', then 'conda init' and reopen the terminal"

echo "==> Homebrew packages"
# Through brew bundle, as brew install would also upgrade packages already present.
printf 'brew "%s"\n' "${packages[@]}" | brew bundle install --no-upgrade --file=-

echo "==> Submodules"
git submodule update --init --recursive

env_name="$(sed -n 's/^name: //p' environment.yml)"
echo "==> Conda environment ${env_name}"
if conda run --name "${env_name}" true 2>/dev/null; then
    conda env update --file environment.yml --prune
else
    conda env create --file environment.yml
fi
python="$(conda run --name "${env_name}" python -c 'import sys; print(sys.executable)')"

brew_prefix="$(brew --prefix)"
jobs="$(sysctl -n hw.logicalcpu)"
echo "==> Build on ${jobs} cores"
# Homebrew's prefix first: CMake also searches PATH's prefixes, where an active Conda environment carries its own zlib and libjpeg.
cmake -S . -B build -DPython3_EXECUTABLE="${python}" -DCMAKE_PREFIX_PATH="${brew_prefix}" \
    -DPATHTRACER_FETCH_ASSETS="${fetch_assets}"
cmake --build build --parallel "${jobs}"

if [[ "${run_tests}" == true ]]; then
    echo "==> Tests"
    ctest --test-dir build --parallel "${jobs}" --output-on-failure
fi

echo "==> Ready: ./build/pathtracer opens the default scene; 'conda activate ${env_name}' for Python"
