#!/usr/bin/env bash
set -euo pipefail

REPO="$(cd "$(dirname "$0")/.." && pwd)"
HOOKS="$REPO/.git/hooks"
mkdir -p "$HOOKS"

cat > "$HOOKS/pre-commit" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
python3 "$(git rev-parse --show-toplevel)/tools/check_leaks.py" --staged
EOF

cat > "$HOOKS/pre-push" << 'EOF'
#!/usr/bin/env bash
set -euo pipefail
python3 "$(git rev-parse --show-toplevel)/tools/check_leaks.py" --pre-push
EOF

chmod +x "$HOOKS/pre-commit" "$HOOKS/pre-push" "$REPO/tools/check_leaks.py"
echo "Installed pre-commit and pre-push leak-check hooks in $HOOKS"
