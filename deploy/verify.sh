#!/usr/bin/env bash
# Smoke test the live site: TLS, health, API, security headers.
set -euo pipefail
URL=${1:-https://ml.willieman.com}
fail=0
check() { if eval "$2" >/dev/null 2>&1; then echo "  ok   $1"; else echo "  FAIL $1"; fail=1; fi; }
check "health"              "curl -sfm 10 $URL/healthz | grep -q true"
check "index page"          "curl -sfm 10 $URL/ | grep -q 'Price Advisor'"
check "products API (52)"   "curl -sfm 10 $URL/api/products | python3 -c 'import json,sys; assert len(json.load(sys.stdin))==52'"
check "recommend API"       "curl -sfm 10 '$URL/api/recommend?product_id=bed1' | grep -q recommended_price"
check "bad input -> 422"    "[ \$(curl -sm 10 -o /dev/null -w '%{http_code}' '$URL/api/recommend?product_id=bed1&unit_cost=-1') = 422 ]"
case "$URL" in https://*)
  check "HTTP redirects to HTTPS" "curl -sIm 10 ${URL/https/http}/ | grep -qi '^location: https'"
  check "HSTS header"         "curl -sIm 10 $URL/ | grep -qi strict-transport-security"
  check "CSP header"          "curl -sIm 10 $URL/ | grep -qi content-security-policy"
  check "certificate valid >14 days" "echo | openssl s_client -servername ${URL#https://} -connect ${URL#https://}:443 2>/dev/null | openssl x509 -noout -checkend 1209600"
  ;;
esac
exit $fail
