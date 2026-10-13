#!/usr/bin/env bash
# Create or update the stack, upload the working tree, and (re)deploy the app via SSM.
#
#   deploy/up.sh                          # https://ml.willieman.com (template default)
#   DOMAIN= deploy/up.sh                  # plain HTTP on the Elastic IP, for testing
set -euo pipefail
source "$(dirname "$0")/_common.sh"
require_iam_user
aws cloudformation describe-stacks --stack-name "$COST_STACK" >/dev/null 2>&1 || {
  echo "Run deploy/deploy_cost.sh first (budget alert)." >&2; exit 1; }

params=()
[ -n "${DOMAIN+x}" ] && params+=("DomainName=$DOMAIN")
[ -n "${ADMIN_EMAIL:-}" ] && params+=("AdminEmail=$ADMIN_EMAIL")

echo "==> Stack $STACK in $AWS_REGION"
aws cloudformation deploy --stack-name "$STACK" --template-file "$ROOT/infra/ec2.yaml" \
  --capabilities CAPABILITY_IAM --no-fail-on-empty-changeset --tags "${TAGS[@]}" \
  ${params[@]+--parameter-overrides "${params[@]}"}

BUCKET=$(out ArtifactBucket)
INSTANCE=$(out InstanceId)

echo "==> Verifying model artifacts before upload"
(cd "$ROOT/app" && python3 -c "
import hashlib, json, pathlib
m = json.loads(pathlib.Path('artifacts/manifest.json').read_text())
for f, h in m.items():
    assert hashlib.sha256(pathlib.Path('artifacts', f).read_bytes()).hexdigest() == h, f
print('    manifest OK:', ', '.join(m))")

echo "==> Uploading release"
tarball=$(mktemp --suffix=.tgz)
trap 'rm -f "$tarball"' EXIT
# Everything git would track minus .gitignore: no venv, no data, no training cache.
(cd "$ROOT" && git ls-files -co --exclude-standard -z | tar -czf "$tarball" --null -T -)
aws s3 cp "$tarball" "s3://$BUCKET/release.tgz" --only-show-errors

echo "==> Waiting for SSM"
state=""
for _ in $(seq 60); do
  state=$(aws ssm describe-instance-information --filters "Key=InstanceIds,Values=$INSTANCE" \
    --query "InstanceInformationList[0].PingStatus" --output text 2>/dev/null || true)
  [ "$state" = "Online" ] && break
  sleep 10
done
[ "$state" = "Online" ] || { echo "instance never came online in SSM" >&2; exit 1; }

echo "==> Deploying (first run waits for bootstrap and builds the image)"
cmd=$(aws ssm send-command --instance-ids "$INSTANCE" --document-name AWS-RunShellScript \
  --parameters 'commands=["until [ -x /usr/local/sbin/pa-deploy.sh ]; do sleep 5; done","/usr/local/sbin/pa-deploy.sh"],executionTimeout=["1500"]' \
  --query Command.CommandId --output text)
while :; do
  status=$(aws ssm get-command-invocation --command-id "$cmd" --instance-id "$INSTANCE" \
    --query Status --output text 2>/dev/null || echo Pending)
  case "$status" in Pending|InProgress|Delayed) sleep 10 ;; *) break ;; esac
done
aws ssm get-command-invocation --command-id "$cmd" --instance-id "$INSTANCE" \
  --query StandardOutputContent --output text | tail -6
[ "$status" = "Success" ] || {
  aws ssm get-command-invocation --command-id "$cmd" --instance-id "$INSTANCE" \
    --query StandardErrorContent --output text >&2
  echo "deploy failed ($status)" >&2; exit 1; }

echo
echo "Site:  $(out SiteUrl)"
dns=$(out DnsRecord); [ "$dns" != "None" ] && echo "DNS:   $dns   <- set at Spaceship, then allow a minute for the certificate"
echo "Shell: $(out ShellCommand)"
echo "Check: deploy/verify.sh    Teardown: deploy/down.sh"
