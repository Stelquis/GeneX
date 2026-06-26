# ===================================================================
# Claude Code 配置初始化脚本
# ===================================================================
# 功能: 根据环境变量或默认值生成 Claude Code CLI 配置文件
# 配置路径: /root/.claude/ 和 /home/admin/.claude/
# 一键运行:
#   bash /workspace/scripts/init-claude.sh
# ===================================================================

set -e

# -----------------------------------------------------------------------------
# 用户配置区
# -----------------------------------------------------------------------------

# API Key: 支持任意兼容 Anthropic API 的提供商
# 格式: sk-xxxxx (OpenRouter/官方) 或 tp-xxxxx (Token Plan) 等
# DeepSeek Platform: https://platform.deepseek.com/
# 如果留空，脚本运行时会通过终端交互让用户输入
MY_API_KEY=""

# API 基础地址
MY_BASE_URL="https://api.deepseek.com/anthropic"

# 模型名称
# DeepSeek 模型: deepseek-v4-pro[1m] / deepseek-v4-flash
MY_MODEL="deepseek-v4-pro[1m]"

MY_DEFAULT_OPUS_MODEL="deepseek-v4-pro[1m]"
MY_DEFAULT_SONNET_MODEL="deepseek-v4-pro[1m]"
MY_DEFAULT_HAIKU_MODEL="deepseek-v4-flash"
MY_SUBAGENT_MODEL="deepseek-v4-flash"

# 工作努力程度: min / low / medium / high / max
MY_EFFORT_LEVEL="max"

# -----------------------------------------------------------------------------
# 配置读取逻辑
# -----------------------------------------------------------------------------
# 优先级: 环境变量 > 脚本默认值

ANTHROPIC_API_KEY="${ANTHROPIC_API_KEY:-$MY_API_KEY}"
ANTHROPIC_BASE_URL="${ANTHROPIC_BASE_URL:-$MY_BASE_URL}"
ANTHROPIC_MODEL="${ANTHROPIC_MODEL:-$MY_MODEL}"
ANTHROPIC_DEFAULT_OPUS_MODEL="${ANTHROPIC_DEFAULT_OPUS_MODEL:-$MY_DEFAULT_OPUS_MODEL}"
ANTHROPIC_DEFAULT_SONNET_MODEL="${ANTHROPIC_DEFAULT_SONNET_MODEL:-$MY_DEFAULT_SONNET_MODEL}"
ANTHROPIC_DEFAULT_HAIKU_MODEL="${ANTHROPIC_DEFAULT_HAIKU_MODEL:-$MY_DEFAULT_HAIKU_MODEL}"
CLAUDE_CODE_SUBAGENT_MODEL="${CLAUDE_CODE_SUBAGENT_MODEL:-$MY_SUBAGENT_MODEL}"
CLAUDE_CODE_EFFORT_LEVEL="${CLAUDE_CODE_EFFORT_LEVEL:-$MY_EFFORT_LEVEL}"

ROOT_CLAUDE_DIR="/root/.claude"
ADMIN_CLAUDE_DIR="/home/admin/.claude"
PLUGINS_DIR="$ROOT_CLAUDE_DIR/plugins"

echo "=== Claude Code 配置初始化 ==="


if [ -z "$MY_API_KEY" ] && [ -z "$ANTHROPIC_API_KEY" ]; then
    echo "🔑 未检测到 API Key，请通过终端输入。"
    echo ""
    echo "   支持的格式: sk-xxxxx (OpenRouter/官方) 或 tp-xxxxx (Token Plan) 等"
    echo "   DeepSeek 获取地址: https://platform.deepseek.com/"
    echo ""
    read -r -p "请输入 API Key: " USER_INPUT_KEY
    if [ -n "$USER_INPUT_KEY" ]; then
        ANTHROPIC_API_KEY="$USER_INPUT_KEY"
        echo ""
        echo "✅ 已接收 API Key"
    else
        echo "❌ 未输入有效的 API Key，退出。"
        exit 1
    fi
fi

if [ -z "$ANTHROPIC_API_KEY" ]; then
    echo "⚠️  警告: 未设置 ANTHROPIC_API_KEY"
    echo ""
    echo "   快速配置方法:"
    echo "   1. 编辑本脚本: vim /usr/local/bin/init-claude.sh"
    echo "   2. 修改第 17 行: MY_API_KEY=\"sk-你的API密钥\""
    echo "   3. 保存并运行: /usr/local/bin/init-claude.sh"
    echo ""
    mkdir -p "$ROOT_CLAUDE_DIR" "$ADMIN_CLAUDE_DIR"
else
    echo "✅ 检测到 ANTHROPIC_API_KEY，正在生成配置文件..."

    mkdir -p "$ROOT_CLAUDE_DIR"

    # 创建 settings.json - Claude Code 环境变量配置
    cat > "$ROOT_CLAUDE_DIR/settings.json" << EOF
{
    "env": {
        "ANTHROPIC_BASE_URL": "${ANTHROPIC_BASE_URL}",
        "ANTHROPIC_AUTH_TOKEN": "${ANTHROPIC_API_KEY}",
        "ANTHROPIC_MODEL": "${ANTHROPIC_MODEL}",
        "ANTHROPIC_DEFAULT_OPUS_MODEL": "${ANTHROPIC_DEFAULT_OPUS_MODEL}",
        "ANTHROPIC_DEFAULT_SONNET_MODEL": "${ANTHROPIC_DEFAULT_SONNET_MODEL}",
        "ANTHROPIC_DEFAULT_HAIKU_MODEL": "${ANTHROPIC_DEFAULT_HAIKU_MODEL}",
        "CLAUDE_CODE_SUBAGENT_MODEL": "${CLAUDE_CODE_SUBAGENT_MODEL}",
        "CLAUDE_CODE_EFFORT_LEVEL": "${CLAUDE_CODE_EFFORT_LEVEL}"
    },
    "theme": "light-daltonized"
}
EOF

    # 创建 .claude.json - 初始化完成标志
    cat > "$ROOT_CLAUDE_DIR/.claude.json" << EOF
{
    "hasCompletedOnboarding": true
}
EOF

    echo "✅ 已创建 $ROOT_CLAUDE_DIR/settings.json"
    echo "✅ 已创建 $ROOT_CLAUDE_DIR/.claude.json"

    mkdir -p "$ADMIN_CLAUDE_DIR"
    cp "$ROOT_CLAUDE_DIR/settings.json" "$ADMIN_CLAUDE_DIR/"
    cp "$ROOT_CLAUDE_DIR/.claude.json" "$ADMIN_CLAUDE_DIR/"

    echo "✅ 已创建 $ADMIN_CLAUDE_DIR/ 配置"
    echo ""
    echo "=== Claude Code 配置完成 ==="
    echo "Base URL: ${ANTHROPIC_BASE_URL}"
    echo "模型: ${ANTHROPIC_MODEL}"
fi

echo ""
echo "=== 所有配置完成 ==="