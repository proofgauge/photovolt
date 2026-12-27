# 太陽電池の出力をグラフから確かめる

この実習では、同じ太陽電池の開放電圧、短絡電流密度、最大出力点を JSON とグラフで確認します。Python 3.11 以上が必要です。プロジェクトのフォルダーで実行してください。

```sh
python -m pip install -e .
photovolt list
photovolt render --preset concentrator-cpv -o cpv.png
photovolt analyze --preset concentrator-cpv --curves --points 401 -o cpv.json
```

## グラフの読み方

- 開放時は電流が 0 で、電圧は `voc_v` です。短絡時は電圧が 0 で、電流密度は `jsc_ma_cm2` です。どちらも外部に取り出せる電力は 0 です。
- 電圧と電流密度の積が最大になる点が最大出力点です。配列の位置は `iv_mpp_index` で確認できます。サンプル数を 3 以上の別の値に変えても、この点と両端の値は変わりません。
- JSON に記録される電流密度は mA/cm²、電力密度は mW/cm² です。大きな値は図中で A/cm²、W/cm² に換算して表示します。

## 単位をそろえて変換効率を求める

1 mW/cm² は 10 W/m² です。500 倍集光の例では入射が 500,000 W/m²、最大出力が約 23,984 mW/cm² なので、変換効率は約 47.97% です。次のコードで、出力から求めた効率と分光放射照度から積分した入射量を確かめられます。

```python
import json
import math
from itertools import pairwise
from pathlib import Path

data = json.loads(Path("cpv.json").read_text(encoding="utf-8"))
iv = data["iv_curve"]
i = data["iv_mpp_index"]
power = 10 * iv["voltage_v"][i] * iv["current_ma_cm2"][i]
curve = data["spectrum_curve"]
samples = zip(curve["wavelength_nm"], curve["irradiance_w_m2_nm"], strict=True)
incident = math.fsum((b - a) * (x + y) / 2 for (a, x), (b, y) in pairwise(samples))
assert math.isclose(incident, data["incident_irradiance_w_m2"])
assert math.isclose(sum(data["power_balance_w_m2"].values()), incident)
assert math.isclose(power / incident, data["efficiency"])
print(f"最大出力 {power:.1f} W/m²、変換効率 {100 * power / incident:.2f}%")
```

## 損失とモデルの限界

`power_balance_w_m2` は入射エネルギーを、透過光、熱緩和、接合・曲線因子による損失、電気出力に分けた値です。`losses.absorbed` は吸収された割合の小計なので、損失に重ねて足さないでください。

`waste_heat_w_m2` は吸収されたエネルギーのうち、電気出力にならなかった部分です。透過光を除き、光として再放出される分を含むため、発熱量の上限として扱います。

スペクトルは 280～2,500 nm の範囲で構成した教材用の近似です。各接合を理想ダイオードとし、直列接続の電流は最も小さい光電流を上限とします。実機の発電量や温度の評価には観測データや放熱条件などが必要です。

次に、`--temp 320` で温度を変えた場合や、`--nonradiative 1` で放射再結合だけにした場合を比較してみてください。温度の単位は K です。

## バンドギャップを変えて理論効率を比較する

AM1.5G、298.15 K、集光倍率 1 の条件で、接合数と下側のバンドギャップだけを変えてみます。

```sh
photovolt optimize --junctions 1
photovolt optimize --bottom-eg 1.12 --curves --points 401 -o candidate.json
photovolt optimize --junctions 2
```

| 条件 | 上側から順に並べたバンドギャップ（eV） | 変換効率 |
| --- | --- | ---: |
| 単接合 | 1.1462 | 33.26% |
| 下側を固定した二接合 | 1.6743 / 1.1200 | 43.54% |
| 両側を探索した二接合 | 1.5517 / 0.9427 | 45.06% |

`candidate.json` の `bandgaps_ev` は先頭が上側、末尾が下側です。`optimization.fixed_bottom_ev` と末尾の値が一致し、上側の値が下側を上回ることを確認してください。最大出力点から効率を計算する手順は前の例と同じです。

この探索では放射再結合のみを仮定し、照射される波長域で効率の山を探します。単接合では 0.02 eV 以下、二接合では各軸 0.05 eV 以下の間隔で調べ、山の周辺を黄金分割法で絞ります。刻み幅より狭い山を見落とす可能性があります。極低温で数値の表現範囲を超える紫外域は探索から外します。表の効率は教材用モデル内の推定値です。
