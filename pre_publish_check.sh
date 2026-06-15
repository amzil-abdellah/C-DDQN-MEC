#!/usr/bin/env bash
# ============================================================================
# C-DDQN-MEC: Pre-publication Verification Script
# ============================================================================
# This script performs the 5 essential checks before publishing the repository
# on GitHub. Run from the root of your local cddqn/ folder.
#
# Usage:
#     cd /path/to/cddqn
#     bash pre_publish_check.sh
#
# Author: Abdellah Amzil et al. (2026)
# ============================================================================

set -e  # Exit on first error (will be overridden per-check)

# Colors for terminal output
RED='\033[0;31m'
GREEN='\033[0;32m'
YELLOW='\033[1;33m'
BLUE='\033[0;34m'
NC='\033[0m'  # No Color

# Counters for summary
PASSED=0
WARNINGS=0
FAILED=0

print_header() {
    echo ""
    echo -e "${BLUE}============================================================${NC}"
    echo -e "${BLUE}  $1${NC}"
    echo -e "${BLUE}============================================================${NC}"
}

print_success() {
    echo -e "${GREEN}[PASS]${NC} $1"
    PASSED=$((PASSED + 1))
}

print_warning() {
    echo -e "${YELLOW}[WARN]${NC} $1"
    WARNINGS=$((WARNINGS + 1))
}

print_failure() {
    echo -e "${RED}[FAIL]${NC} $1"
    FAILED=$((FAILED + 1))
}

# ============================================================================
# CHECK 1: No sensitive information
# ============================================================================
print_header "CHECK 1/5 — Sensitive information scan"

# 1a. Absolute paths (Windows)
echo "  Scanning for Windows absolute paths..."
WIN_PATHS=$(grep -rEn 'C:\\\\|D:\\\\|E:\\\\|C:/|D:/|E:/' --include="*.py" --include="*.yaml" --include="*.sh" . 2>/dev/null || true)
if [ -z "$WIN_PATHS" ]; then
    print_success "No Windows absolute paths found"
else
    print_failure "Windows absolute paths detected:"
    echo "$WIN_PATHS" | head -10
fi

# 1b. Absolute paths (Linux/Mac)
echo "  Scanning for Linux/Mac absolute paths..."
UNIX_PATHS=$(grep -rEn '/Users/|/home/[a-zA-Z0-9_-]+/' --include="*.py" --include="*.yaml" --include="*.sh" . 2>/dev/null | grep -v "/home/runner" || true)
if [ -z "$UNIX_PATHS" ]; then
    print_success "No Unix-style absolute paths found"
else
    print_warning "Unix absolute paths detected (review manually):"
    echo "$UNIX_PATHS" | head -10
fi

# 1c. Email addresses (excluding the author's published email)
echo "  Scanning for email addresses..."
EMAILS=$(grep -rEn '[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}' --include="*.py" --include="*.yaml" --include="*.sh" . 2>/dev/null | grep -v "a.amzil@uhp.ac.ma" || true)
if [ -z "$EMAILS" ]; then
    print_success "No unexpected email addresses found"
else
    print_warning "Email addresses detected (review manually):"
    echo "$EMAILS" | head -5
fi

# 1d. Credentials
echo "  Scanning for credentials and secrets..."
CREDS=$(grep -rEn 'password\s*=|api_key\s*=|secret_key\s*=|access_token\s*=|aws_key' --include="*.py" --include="*.yaml" . 2>/dev/null || true)
if [ -z "$CREDS" ]; then
    print_success "No credentials or API keys found"
else
    print_failure "Potential credentials detected:"
    echo "$CREDS" | head -5
fi

# 1e. Personal author names beyond standard attribution
echo "  Scanning for personal identifiers..."
PERSONAL=$(grep -rin "abdellah\|amzil" --include="*.py" --include="*.yaml" . 2>/dev/null | grep -v "amzil-abdellah" | grep -vi "author" || true)
if [ -z "$PERSONAL" ]; then
    print_success "No unexpected personal identifiers in code"
else
    print_warning "Personal identifiers detected (review):"
    echo "$PERSONAL" | head -5
fi

# ============================================================================
# CHECK 2: requirements.txt completeness
# ============================================================================
print_header "CHECK 2/5 — requirements.txt validation"

if [ ! -f "requirements.txt" ]; then
    print_failure "requirements.txt is MISSING"
else
    REQ_LINES=$(grep -c "^[a-zA-Z]" requirements.txt 2>/dev/null || echo 0)
    REQ_SIZE=$(wc -c < requirements.txt)
    
    echo "  requirements.txt: $REQ_LINES dependencies, $REQ_SIZE bytes"
    
    if [ "$REQ_LINES" -lt 3 ]; then
        print_failure "requirements.txt seems incomplete ($REQ_LINES dependencies — expected ≥ 5)"
    elif [ "$REQ_LINES" -lt 5 ]; then
        print_warning "requirements.txt may be incomplete ($REQ_LINES dependencies — verify all imports are covered)"
    else
        print_success "requirements.txt has $REQ_LINES dependencies"
    fi
    
    # Check that critical packages are listed
    for pkg in torch numpy matplotlib pyyaml; do
        if grep -qi "^$pkg" requirements.txt; then
            print_success "  → $pkg is listed"
        else
            print_warning "  → $pkg NOT FOUND in requirements.txt (may be needed)"
        fi
    done
    
    # Check for version pinning
    UNPINNED=$(grep -cE "^[a-zA-Z0-9_-]+$" requirements.txt 2>/dev/null || echo 0)
    if [ "$UNPINNED" -gt 0 ]; then
        print_warning "$UNPINNED dependencies have NO version specification (consider adding >= or == constraints)"
    else
        print_success "All dependencies have version constraints"
    fi
fi

# Detect imports actually used in the code
echo "  Scanning Python imports in source files..."
ACTUAL_IMPORTS=$(grep -rh "^import \|^from " --include="*.py" . 2>/dev/null | \
                 grep -v "from \." | grep -v "from cddqn" | \
                 awk '{print $2}' | cut -d. -f1 | sort -u)

# Check for imports not in requirements.txt
echo "  Cross-checking imports against requirements.txt..."
MISSING_DEPS=""
for imp in $ACTUAL_IMPORTS; do
    # Skip standard library
    if [[ "$imp" =~ ^(os|sys|time|json|random|math|copy|itertools|collections|argparse|logging|pickle|datetime|pathlib|re|typing|warnings|io|abc|functools|threading|multiprocessing|subprocess|glob|shutil)$ ]]; then
        continue
    fi
    # Map common import names to package names
    pkg_name="$imp"
    case "$imp" in
        cv2) pkg_name="opencv-python" ;;
        sklearn) pkg_name="scikit-learn" ;;
        yaml) pkg_name="pyyaml" ;;
        PIL) pkg_name="pillow" ;;
    esac
    
    if [ -f "requirements.txt" ] && ! grep -qi "^$pkg_name\|^$imp" requirements.txt; then
        MISSING_DEPS="$MISSING_DEPS $imp"
    fi
done

if [ -n "$MISSING_DEPS" ]; then
    print_warning "Possible missing dependencies in requirements.txt:$MISSING_DEPS"
else
    print_success "All detected imports appear to be covered"
fi

# ============================================================================
# CHECK 3: Random seeds for reproducibility
# ============================================================================
print_header "CHECK 3/5 — Random seed reproducibility"

SEED_PATTERNS=("random.seed" "np.random.seed" "numpy.random.seed" "torch.manual_seed" "torch.cuda.manual_seed")
FOUND_SEEDS=0

for pattern in "${SEED_PATTERNS[@]}"; do
    COUNT=$(grep -rn "$pattern" --include="*.py" . 2>/dev/null | wc -l)
    if [ "$COUNT" -gt 0 ]; then
        echo "  Found '$pattern' in $COUNT location(s)"
        FOUND_SEEDS=$((FOUND_SEEDS + 1))
    fi
done

if [ "$FOUND_SEEDS" -eq 0 ]; then
    print_failure "NO random seed control detected — reproducibility is NOT guaranteed"
    echo "    → You committed to Nseeds=10 reproducibility in the paper."
    echo "    → Add: random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)"
elif [ "$FOUND_SEEDS" -lt 3 ]; then
    print_warning "Only $FOUND_SEEDS seed-control mechanisms found — recommend all 3 (random, numpy, torch)"
else
    print_success "Seed control found in $FOUND_SEEDS mechanisms (good for reproducibility)"
fi

# Check if CUDA determinism is enforced
if grep -rqn "torch.backends.cudnn.deterministic" --include="*.py" . 2>/dev/null; then
    print_success "CUDA determinism enforced (cudnn.deterministic=True)"
else
    print_warning "Consider setting torch.backends.cudnn.deterministic=True for full reproducibility"
fi

# ============================================================================
# CHECK 4: Essential repository files
# ============================================================================
print_header "CHECK 4/5 — Essential repository files"

# README
if [ -f "README.md" ]; then
    SIZE=$(wc -c < README.md)
    if [ "$SIZE" -lt 1000 ]; then
        print_warning "README.md exists but is very short ($SIZE bytes — recommend ≥ 2000 bytes)"
    else
        print_success "README.md present ($SIZE bytes)"
    fi
else
    print_failure "README.md is MISSING — critical for any public repo"
fi

# LICENSE
if [ -f "LICENSE" ] || [ -f "LICENSE.md" ] || [ -f "LICENSE.txt" ]; then
    print_success "LICENSE file present"
else
    print_failure "LICENSE file is MISSING — critical for legal use of code"
fi

# .gitignore
if [ -f ".gitignore" ]; then
    print_success ".gitignore present"
    # Check for common patterns
    for pattern in "__pycache__" "*.pyc" ".env" "venv"; do
        if grep -q "$pattern" .gitignore; then
            print_success "  → .gitignore covers '$pattern'"
        else
            print_warning "  → .gitignore may not cover '$pattern'"
        fi
    done
else
    print_failure ".gitignore is MISSING — risk of committing build artifacts"
fi

# Citation info in README
if [ -f "README.md" ]; then
    if grep -qi "@article\|@inproceedings\|bibtex\|cite" README.md; then
        print_success "Citation information found in README.md"
    else
        print_warning "No citation info detected in README.md (consider adding BibTeX entry)"
    fi
fi

# ============================================================================
# CHECK 5: Code executability (lightweight check)
# ============================================================================
print_header "CHECK 5/5 — Code executability (basic syntax check)"

if command -v python3 > /dev/null 2>&1; then
    PYTHON_CMD="python3"
elif command -v python > /dev/null 2>&1; then
    PYTHON_CMD="python"
else
    print_failure "Python not found in PATH"
    PYTHON_CMD=""
fi

if [ -n "$PYTHON_CMD" ]; then
    # Syntax check on all Python files
    SYNTAX_OK=0
    SYNTAX_FAIL=0
    SYNTAX_ERRORS=""
    
    while IFS= read -r pyfile; do
        if $PYTHON_CMD -m py_compile "$pyfile" 2>/dev/null; then
            SYNTAX_OK=$((SYNTAX_OK + 1))
        else
            SYNTAX_FAIL=$((SYNTAX_FAIL + 1))
            SYNTAX_ERRORS="$SYNTAX_ERRORS\n$pyfile"
        fi
    done < <(find . -name "*.py" -not -path "./venv/*" -not -path "./.venv/*" -not -path "./__pycache__/*")
    
    if [ "$SYNTAX_FAIL" -eq 0 ]; then
        print_success "All $SYNTAX_OK Python files have valid syntax"
    else
        print_failure "$SYNTAX_FAIL Python file(s) have syntax errors:"
        echo -e "$SYNTAX_ERRORS"
    fi
    
    # Try to run import check on main entry points
    for entry in "train.py" "evaluate.py"; do
        if [ -f "$entry" ]; then
            if $PYTHON_CMD -c "import ast; ast.parse(open('$entry').read())" 2>/dev/null; then
                print_success "Entry point '$entry' parses successfully"
            else
                print_failure "Entry point '$entry' has parsing issues"
            fi
        fi
    done
fi

# Clean up py_compile artifacts
find . -name "__pycache__" -type d -exec rm -rf {} + 2>/dev/null || true

# ============================================================================
# FINAL SUMMARY
# ============================================================================
print_header "VERIFICATION SUMMARY"

echo ""
echo -e "  ${GREEN}Passed checks  : $PASSED${NC}"
echo -e "  ${YELLOW}Warnings       : $WARNINGS${NC}"
echo -e "  ${RED}Failed checks  : $FAILED${NC}"
echo ""

if [ "$FAILED" -eq 0 ] && [ "$WARNINGS" -eq 0 ]; then
    echo -e "${GREEN}╔════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${GREEN}║  ✓ READY TO PUBLISH — All checks passed.                    ║${NC}"
    echo -e "${GREEN}╚════════════════════════════════════════════════════════════╝${NC}"
    exit 0
elif [ "$FAILED" -eq 0 ]; then
    echo -e "${YELLOW}╔════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${YELLOW}║  ⚠ ALMOST READY — Review warnings above before publishing. ║${NC}"
    echo -e "${YELLOW}╚════════════════════════════════════════════════════════════╝${NC}"
    exit 0
else
    echo -e "${RED}╔════════════════════════════════════════════════════════════╗${NC}"
    echo -e "${RED}║  ✗ NOT READY — Fix the failed checks before publishing.    ║${NC}"
    echo -e "${RED}╚════════════════════════════════════════════════════════════╝${NC}"
    exit 1
fi
