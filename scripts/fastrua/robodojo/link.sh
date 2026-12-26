#!/bin/bash
# Put Fast-RUA's policy and ours into the RoboDojo clone in our folder, and a stand-in for conda that only
# activates virtual environments by path (RoboDojo's scripts call `conda activate`).
cd "$(dirname "$0")/../../../.."; P=robodojo/RoboDojo/XPolicyLab/policy; H=Fast-RUA/harness; S=duplex/scripts/fastrua/robodojo
ln -sfn $PWD/$H/xpolicylab/RuaHarness $P/RuaHarness
mkdir -p $P/RuaDuplex; cp $H/xpolicylab/RuaHarness/{eval.sh,setup_eval_env_client.sh,setup_eval_policy_server.sh} $P/RuaDuplex/
sed 's/^policy_name: .*/policy_name: RuaDuplex/' $H/xpolicylab/RuaHarness/deploy.yml > $P/RuaDuplex/deploy.yml
cp $S/policy/*.py $P/RuaDuplex/
grep -q ROBODOJO_LAYOUT_IDS robodojo/RoboDojo/env/seed_manager/seed_manager.py || git -C robodojo/RoboDojo apply $PWD/$H/scripts/patches/robodojo-layout-ids.patch
C=robodojo/conda; mkdir -p $C/bin $C/etc/profile.d
printf '#!/bin/bash\n[ "$1 $2" = "info --base" ] && echo %s\n' "$PWD/$C" > $C/bin/conda; chmod +x $C/bin/conda
cat > $C/etc/profile.d/conda.sh <<'X'
conda() { case $1 in activate) . "$2/bin/activate";; deactivate) [ -z "${VIRTUAL_ENV:-}" ] || deactivate;; *) command conda "$@";; esac; }
X
