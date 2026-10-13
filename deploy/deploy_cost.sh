#!/usr/bin/env bash
# Once: a $15/month budget alert on project=price-advisor. Kept when the app is torn down.
set -euo pipefail
source "$(dirname "$0")/_common.sh"
require_iam_user
aws cloudformation deploy --stack-name "$COST_STACK" --template-file "$ROOT/infra/cost.yaml" \
  --no-fail-on-empty-changeset --tags "${TAGS[@]}"
echo "Budget stack $COST_STACK ready."
