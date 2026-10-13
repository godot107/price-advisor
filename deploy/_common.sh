# Shared settings for deploy scripts. Source, don't run.
STACK=${STACK:-price-advisor}
COST_STACK=${COST_STACK:-price-advisor-cost}
export AWS_REGION=${AWS_REGION:-us-east-1}
ROOT=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)

# shared/TAGGING.md: CloudFormation copies stack tags to every taggable resource.
TAGS=(project=price-advisor environment=prod owner=williemaize cost-center=personal
      managed-by=cloudformation component=app repository=github.com/godot107/price-advisor)

require_iam_user() {
  local arn
  arn=$(aws sts get-caller-identity --query Arn --output text) || {
    echo "No AWS session: run 'aws login' first." >&2; exit 1; }
  case "$arn" in
    *:root) echo "Refusing to deploy as the root user. 'aws login' as WillieMaize." >&2; exit 1 ;;
  esac
}

out() {
  aws cloudformation describe-stacks --stack-name "$STACK" \
    --query "Stacks[0].Outputs[?OutputKey=='$1'].OutputValue" --output text
}
