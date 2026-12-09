#!/usr/bin/env sh
set -eu

REPO="https://github.com/SherkhanAI/parsebench.git"
EXTRAS="${PARSEBENCH_EXTRAS:-}"

echo "Installing parsebench CLI..."
if command -v uv >/dev/null 2>&1; then
  if [ -n "$EXTRAS" ]; then
    uv tool install --force "parsebench[$EXTRAS] @ git+$REPO"
  else
    uv tool install --force "git+$REPO"
  fi
elif command -v pipx >/dev/null 2>&1; then
  pipx install --force "git+$REPO"
else
  python3 -m pip install --user --upgrade "git+$REPO"
fi

echo ""
echo "Done! Run 'parsebench' or 'parsebench doctor' to get started."
echo "Optional local Apple Silicon / DLA extras:"
echo "  PARSEBENCH_EXTRAS=mlx,torch,cv,api curl -fsSL https://raw.githubusercontent.com/SherkhanAI/parsebench/main/install.sh | sh"
