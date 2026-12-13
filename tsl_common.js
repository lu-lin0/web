// ===== 共用：特徵提取 + Cascade A（與後端 face.py / pnew.py / cascade_a.py 對齊）=====
const TSL_BASE = "./tfjs_output";
const FEATURE_DIM = 198;
const POSE_INDICES = [11, 12, 13, 14, 15, 16];
const FACE_REGION_INDICES = {
  right_eyebrow: [46, 52, 55, 107, 105, 70],
  left_eyebrow: [276, 282, 285, 336, 334, 300],
  left_eye: [362, 374, 263, 386, 385],
  right_eye: [33, 145, 133, 158, 159],
  nose: [6, 129, 98, 2, 327, 358],
  mouth: [61, 91, 17, 321, 291, 267, 0, 37],
  forehead: [9, 284, 297, 10, 67, 54],
  chin: [152, 400, 431, 406, 18, 182, 211, 176]
};

// ---------- 特徵提取（同 get_keypoints） ----------
function averagePoint(points) {
  const valid = points.filter(Boolean);
  if (!valid.length) return null;
  const s = valid.reduce((a, p) => ({ x: a.x + p.x, y: a.y + p.y, z: a.z + (p.z || 0) }), { x: 0, y: 0, z: 0 });
  return { x: s.x / valid.length, y: s.y / valid.length, z: s.z / valid.length };
}
function getFaceReferencePoints(results) {
  const face = results.faceLandmarks;
  if (!face || !face.length) return null;
  const out = {};
  for (const [name, idx] of Object.entries(FACE_REGION_INDICES)) {
    const p = averagePoint(idx.map((i) => face[i]));
    if (p) out[name] = p;
  }
  return Object.keys(out).length ? out : null;
}
function getHandFaceFeatures(hand, facePoints, width) {
  const names = Object.keys(FACE_REGION_INDICES);
  if (!hand || !facePoints || !(width >= 1e-2)) return new Array(names.length * 3).fill(NaN);
  return names.flatMap((n) => {
    const f = facePoints[n];
    return f ? [(hand.x - f.x) / width, (hand.y - f.y) / width, (hand.z - f.z) / width] : [NaN, NaN, NaN];
  });
}
function extractNormalizedKeypoints(results) {
  const features = [];
  let cx = 0, cy = 0, cz = 0, sw = NaN;
  const pose = results.poseLandmarks;
  const l = pose?.[11], r = pose?.[12];
  const width = l && r ? Math.hypot(l.x - r.x, l.y - r.y) : NaN;
  if (width >= 1e-3) {
    sw = width;
    cx = (l.x + r.x) / 2; cy = (l.y + r.y) / 2; cz = ((l.z || 0) + (r.z || 0)) / 2;
    for (const i of POSE_INDICES) {
      const p = pose[i];
      features.push((p.x - cx) / sw, (p.y - cy) / sw, ((p.z || 0) - cz) / sw, p.visibility || 0);
    }
  } else {
    features.push(...new Array(24).fill(NaN));
  }
  for (const hand of [results.leftHandLandmarks, results.rightHandLandmarks]) {
    if (hand && hand.length === 21 && Number.isFinite(sw)) {
      for (const p of hand) features.push((p.x - cx) / sw, (p.y - cy) / sw, (p.z || 0) / sw);
    } else {
      features.push(...new Array(63).fill(NaN));
    }
  }
  const fp = getFaceReferencePoints(results);
  for (const hand of [results.leftHandLandmarks, results.rightHandLandmarks]) {
    features.push(...getHandFaceFeatures(hand ? averagePoint(hand) : null, fp, sw));
  }
  return features;
}

// ---------- 時間標準化與補值（同 normalize_FeaVal / interpolate_nan_features） ----------
// 完全複製 pnew.py normalize_FeaVal：特徵用 scipy interp1d 規則（缺值會沿線性內插擴散成 NaN），
// 有效性遮罩 VM 另外用「原始幀是否有效」計算。回傳 { X, VM }
function resample(seq, n) {
  const T = seq.length, last = T - 1;
  const valid = seq.map((f) => f.map((v) => (Number.isFinite(v) ? 1 : 0)));
  const step = last / (n - 1);
  const pos = Array.from({ length: n }, (_, i) => (i === n - 1 ? last : i * step)); // 同 np.linspace
  if (T === n) return { X: seq, VM: valid };
  if (T > n) {
    const idx = pos.map((p) => Math.floor(p));
    return { X: idx.map((i) => seq[i]), VM: idx.map((i) => valid[i]) };
  }
  const X = [], VM = [];
  for (const p of pos) {
    // scipy：hi = searchsorted(p) 夾在 [1, last]，lo = hi - 1
    const hi = Math.min(Math.max(Math.ceil(p), 1), last), lo = hi - 1;
    X.push(seq[lo].map((v, j) => (seq[hi][j] - v) * (p - lo) + v));
    // VM：只有內插用到的兩幀都有效才為 1；剛好落在原幀上只看該幀 (np.isclose)
    const r = Math.round(p);
    const exact = Math.abs(p - r) <= 1e-8 + 1e-5 * Math.abs(r);
    const l = exact ? r : Math.floor(p), u = exact ? r : Math.ceil(p);
    VM.push(valid[l].map((v, j) => v * valid[u][j]));
  }
  return { X, VM };
}
function fillMissing(frames) {
  const out = frames.map((f) => f.slice());
  for (let j = 0; j < FEATURE_DIM; j++) {
    const idx = [];
    out.forEach((f, i) => { if (Number.isFinite(f[j])) idx.push(i); });
    if (idx.length < 2) {
      const v = idx.length ? out[idx[0]][j] : 0;
      out.forEach((f) => { f[j] = v; });
      continue;
    }
    let k = 0;
    for (let i = 0; i < out.length; i++) {
      if (Number.isFinite(frames[i][j])) continue;
      while (k < idx.length - 2 && idx[k + 1] < i) k++;
      const a = idx[k], b = idx[k + 1];
      out[i][j] = frames[a][j] + ((frames[b][j] - frames[a][j]) / (b - a)) * (i - a);
    }
  }
  return out;
}

// ---------- Cascade A ----------
const Cascade = {
  cfg: null, groupModel: null, wordModels: {}, seqLen: 30,

  async load() {
    await tf.ready();
    this.cfg = await (await fetch(`${TSL_BASE}/cascade_config.json`)).json();
    this.seqLen = this.cfg.seq_len;
    this.groupModel = await tf.loadLayersModel(`${TSL_BASE}/group_classifier/model.json`);
    const dim = this.groupModel.inputs[0].shape[2];
    if (dim !== FEATURE_DIM * 2) throw new Error(`群組模型輸入維度 ${dim}，預期 ${FEATURE_DIM * 2}`);
    // 詞彙模型：兩個一起預先載入，避免第一次辨識卡頓
    for (const g of this.cfg.group_names) {
      const m = await tf.loadLayersModel(`${TSL_BASE}/${g}/model.json`);
      const expect = this.cfg.groups[g].selected.length * 2;
      if (m.inputs[0].shape[2] !== expect) throw new Error(`${g} 輸入維度 ${m.inputs[0].shape[2]}，預期 ${expect}`);
      this.wordModels[g] = m;
    }
  },

  // sequence: 收集到的原始幀（可含 NaN），回傳 {label, word, group, confidence, groupConfidence}
  predict(sequence) {
    const n = this.seqLen;
    const rs = resample(sequence, n);
    const X = fillMissing(rs.X);   // 補值後特徵
    const VM = rs.VM;              // 有效性遮罩

    return tf.tidy(() => {
      // 第一階段：群組分類（輸入 [X, VM] = 396 維）
      const groupInput = tf.tensor3d([X.map((f, i) => f.concat(VM[i]))], [1, n, FEATURE_DIM * 2]);
      const gp = Array.from(this.groupModel.predict(groupInput).dataSync());
      const gIdx = gp.indexOf(Math.max(...gp));
      const gName = this.cfg.group_names[gIdx];
      const g = this.cfg.groups[gName];

      // 第二階段：套用該群組的特徵遮罩（apply_feature_mask：選取特徵 + 選取 VM）
      const sel = g.selected;
      const wordInput = tf.tensor3d(
        [X.map((f, i) => sel.map((c) => f[c]).concat(sel.map((c) => VM[i][c])))],
        [1, n, sel.length * 2]
      );
      const wp = Array.from(this.wordModels[gName].predict(wordInput).dataSync());
      const wIdx = wp.indexOf(Math.max(...wp));
      return {
        label: g.labels[wIdx], word: g.words[wIdx], group: gName,
        confidence: wp[wIdx] * 100, groupConfidence: gp[gIdx] * 100
      };
    });
  }
};
