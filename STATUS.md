# STATUS

製品は完成し ShadeWave に組み込み済み (v0.2.0)。概要は `README.md`、実験の結論と過去の整理は `eval/RESULTS.md`。

## ディスクの整理 3 (2026-12-23、ユーザ承認)

`~/.Trash/nagi_inpaint2_20261223/` へ移した (完全削除はしていない。ゴミ箱を空にすると約 0.4GB 空く)。

| 移したもの | 空く量 | 理由 | 戻し方 |
|---|---|---|---|
| `models/big-lama.pt` と `models/yoeo/.cache` | 196MB | ShadeWave 側と同じ中身の別コピーだった | 移した直後に下の `fetch --mirror` で ShadeWave 側へのハードリンクとして置き直し済み |
| `external/MobileSAM/` | 158MB | `data/masks_dict.py` (マスク辞書の再生成) だけが使う。shards が無いのでもともと動かない。テストは `cache/mask_dict.npz` を読む | `git clone https://github.com/ChaoningZhang/MobileSAM.git external/MobileSAM && git -C external/MobileSAM checkout f706ad9` (重みも同梱) |
| `external/libraw_enhanced/` と `metal` リンク | 39MB | `data/` のベンチ作成スクリプト 4 本と `probes/p5` `p7` だけが使う。製品経路とテストは使わない | ShadeWave の `external/libraw_enhanced` (commit 3bb0eb1) をビルド済み `.so` と `third_party/libraw-install` ごとコピーし、`metal -> external/libraw_enhanced/core/metal` を張り、`pyproject.toml` に `[tool.pixi.activation.env] PYTHONPATH = "$PIXI_PROJECT_ROOT/external/libraw_enhanced"` を戻す (詳細は git の 218705f 時点の `pyproject.toml`) |
| `nagi_inpaint2.egg-info/`、`__pycache__/` 4 か所 | 2MB | ビルドの残りかす。開発インストールは `.pixi` 内の dist-info で動く | 不要 (自動で作られる) |

**重みについて**: `models/` の 14 件はすべて `~/PythonProjects/ShadeWave/checkpoints/nagi_inpaint2/` とハードリンクで共有しているので、
こちらだけ消しても容量は空かない (clone-du はハードリンクを数え過ぎ、両方とも 4.2G と出る)。消えた場合の取り直し:

```bash
pixi run python -m nagi_inpaint2.fetch --dest models --mirror ~/PythonProjects/ShadeWave/checkpoints/nagi_inpaint2   # ローカルから
pixi run python -m nagi_inpaint2.fetch --dest models                                                                   # ネットから
```

取得元とリビジョン、sha256 は `nagi_inpaint2/assets.py` に書いてある。2026-12-23 時点で 4 つの URL はすべて 200 応答、HF の ETag は sha256 と一致した。

**確認**: `fetch --check --deep` で 14/14 件そろっている。`pixi run test` は 58 件すべて通った (3 分)。

**変更**: `pyproject.toml` から libraw_enhanced の PYTHONPATH と `check-lre` `check-metal` タスクを外した。
これに合わせて `pixi.lock` の自パッケージのハッシュが変わった (依存関係は変わっていない)。

**残したもの**: `cache/` (前回残すと決めたもの)、`out/*` の人手判定の記録、`probes/`、`.pixi/`、`docs/`。

**動かなくなったもの**: pixi タスク `probe-decode` (`probes/p5`)。`data/` のベンチ作成はもともと動かない (shards と RAW が無い)。
