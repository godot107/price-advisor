#!/usr/bin/env bash
# Delete the app stack (instance, Elastic IP, bucket). The budget stack is kept.
set -euo pipefail
source "$(dirname "$0")/_common.sh"
require_iam_user
BUCKET=$(out ArtifactBucket)
echo "==> Emptying $BUCKET"
aws s3 rm "s3://$BUCKET" --recursive --only-show-errors
echo "==> Deleting stack $STACK"
aws cloudformation delete-stack --stack-name "$STACK"
aws cloudformation wait stack-delete-complete --stack-name "$STACK"
echo "Done. NOW delete the ml A record at Spaceship: a record pointing at a released"
echo "Elastic IP can be taken over by whoever gets that IP next."
