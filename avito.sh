#!/usr/bin/env bash
# Запуск из терминала JupyterHub: bash avito.sh [--device cuda] [--trials N] [--epochs N]
set -euo pipefail

cd -- "$(dirname -- "${BASH_SOURCE[0]}")"
version=$(tr -d '[:space:]' < .python-version)
env_dir="${AVITO_ENV_DIR:-$PWD/.venv}"
if [[ "$env_dir" != /* || ! "$version" =~ ^[0-9]+\.[0-9]+$ ]]; then
    echo "Проверьте версию в .python-version и абсолютный путь AVITO_ENV_DIR." >&2
    exit 1
fi
kernel="avito-recsys"

# Не подмешиваем пакеты общего окружения JupyterHub.
unset PYTHONPATH PYTHONHOME PIP_USER PIP_TARGET PIP_PREFIX
export PYTHONNOUSERSITE=1

matches_python() {
    local actual
    actual=$("$1" -I -S -c 'import sys; print("%d.%d" % sys.version_info[:2])') || return 1
    if [[ "${actual%$'\r'}" != "$version" ]]; then
        echo "$1 сообщает версию $actual, требуется $version." >&2
        return 1
    fi
}

# Не перезаписываем среду, созданную под другую версию Python.
if [[ -e "$env_dir" && ! -f "$env_dir/conda-meta/history" ]] && ! matches_python "$env_dir/bin/python"; then
    env_dir="$env_dir-$version"
    echo "Сохраняю прежнюю среду и использую $env_dir"
elif [[ -d "$env_dir/conda-meta" && ! -f "$env_dir/bin/python$version" ]]; then
    env_dir="$env_dir-$version"
fi

if [[ ! -e "$env_dir" ]]; then
    echo "Создаю окружение Python $version в $env_dir"
    if command -v "python$version" >/dev/null && matches_python "python$version"; then
        "python$version" -m venv "$env_dir"
    elif command -v python3 >/dev/null && matches_python python3; then
        python3 -m venv "$env_dir"
    elif command -v uv >/dev/null; then
        uv venv --python "$version" --seed "$env_dir"
    elif command -v conda >/dev/null; then
        conda create --yes --prefix "$env_dir" "python=$version" pip
    else
        echo "Для создания окружения нужен Python $version, uv или Conda." >&2
        exit 1
    fi
fi

if [[ -f "$env_dir/pyvenv.cfg" && -f "$env_dir/bin/activate" ]]; then
    source "$env_dir/bin/activate"
elif [[ -d "$env_dir/conda-meta" ]]; then
    source "$(conda info --base)/etc/profile.d/conda.sh"
    conda activate "$env_dir"
else
    echo "В $env_dir нет подходящего окружения Linux. Существующие файлы сохранены." >&2
    exit 1
fi

python="$env_dir/bin/python"
if [[ -x "$env_dir/bin/python$version" ]]; then
    python="$env_dir/bin/python$version"
fi
if ! matches_python "$python"; then
    echo "Не удалось проверить $python. Существующие файлы сохранены." >&2
    echo 'При Permission denied попробуйте AVITO_ENV_DIR="$HOME/.venvs/avito-recsys" bash avito.sh --setup-only' >&2
    exit 1
fi
"$python" -c 'import sys; print("Python", sys.version.split()[0], sys.executable)'

echo "Устанавливаю зависимости проекта и ipykernel"
"$python" -m pip install -r requirements.txt
"$python" -m pip check
"$python" -m ipykernel install --user --name "$kernel" --display-name "Python $version ($kernel)" \
    --env PYTHONNOUSERSITE 1 --env PYTHONPATH "" --env PATH "$PATH"

if [[ ${1:-} == --setup-only ]]; then
    echo "Окружение готово. Выберите ядро Python $version ($kernel) в JupyterHub."
    exit 0
fi

for name in history catalog requests requests_extra; do
    if [[ ! -r "data/$name.parquet" ]]; then
        echo "Не удалось прочитать $PWD/data/$name.parquet" >&2
        exit 1
    fi
done

echo "Запускаю обучение и прогноз с CatBoost"
exec "$python" -u -m src.main --ranker catboost "$@"
