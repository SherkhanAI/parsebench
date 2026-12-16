#!/usr/bin/env sh
set -eu

REPO="https://github.com/SherkhanAI/parsebench.git"
EXTRAS="${PARSEBENCH_EXTRAS:-}"
REF="${PARSEBENCH_REF:-}"
SPEC="parsebench${EXTRAS:+[$EXTRAS]} @ git+$REPO${REF:+@$REF}"

echo "Installing parsebench CLI..."
if command -v uv >/dev/null 2>&1; then
  uv tool install --force "$SPEC"
elif command -v pipx >/dev/null 2>&1; then
  pipx install --force "$SPEC"
else
  python3 -m pip install --user --upgrade "$SPEC"
fi

echo ""
echo "Done! Run 'parsebench' or 'parsebench doctor' to get started."
echo "Optional local Apple Silicon / DLA extras:"
echo "  PARSEBENCH_EXTRAS=mlx,torch,cv,api PARSEBENCH_REF=$REF sh install.sh"
