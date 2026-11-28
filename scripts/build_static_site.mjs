// Xuất dashboard thành một trang tĩnh để đưa lên Vercel (hoặc bất kỳ host tĩnh nào).
//
//   node scripts/build_static_site.mjs            -> ghi ra thư mục site/
//
// Máy chủ FastAPI và pipeline YOLO không chạy được trên host tĩnh (PyTorch vượt
// xa giới hạn dung lượng của hàm serverless). Vì vậy bản trực tuyến là bản trình
// diễn: nó đọc đúng kết quả đã tính sẵn và commit trong data/outputs/, qua đúng
// giao diện dashboard, chỉ thay các endpoint /api/* bằng tệp JSON tương ứng.
// Không cần cài gói npm nào - chỉ dùng thư viện chuẩn của Node.

import crypto from 'node:crypto';
import fs from 'node:fs';
import path from 'node:path';
import { fileURLToPath } from 'node:url';

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), '..');
const OUT = path.join(ROOT, process.argv[2] || 'site');
const DATA = path.join(OUT, 'data');

const read = (p) => JSON.parse(fs.readFileSync(path.join(ROOT, p), 'utf-8'));
const write = (name, obj) =>
  fs.writeFileSync(path.join(DATA, name), JSON.stringify(obj));

// Đọc ngưỡng thẳng từ tệp cấu hình để trang tĩnh không lệch với pipeline.
function yamlNumber(text, key, fallback) {
  const m = text.match(new RegExp(`^\\s*${key}:\\s*([0-9.]+)`, 'm'));
  return m ? Number(m[1]) : fallback;
}
function yamlString(text, key, fallback) {
  const m = text.match(new RegExp(`^\\s*${key}:\\s*(.+)$`, 'm'));
  return m ? m[1].trim().replace(/^['"]|['"]$/g, '') : fallback;
}

// Giống privacy/public_view.py: public_summary - loại có < 5 sự kiện gộp vào "other".
function pubSummary(sum, k = 5) {
  const out = { ...sum };
  if (sum.by_type) {
    const by = {}; let rest = 0;
    for (const [t, n] of Object.entries(sum.by_type)) { if (n >= k) by[t] = n; else rest += n; }
    if (rest) by.other = rest;
    out.by_type = by;
  }
  return out;
}

fs.rmSync(OUT, { recursive: true, force: true });
fs.mkdirSync(DATA, { recursive: true });

const results = read('data/outputs/results.json');
const cfgText = fs.readFileSync(path.join(ROOT, 'configs/synthetic.yaml'), 'utf-8');

// Video minh hoạ: đoạn cắt ngắn đã chuyển mã H.264 để mọi trình duyệt phát được.
// Trang tĩnh là trang CÔNG KHAI, nên chỉ nhận video MÔ PHỎNG (kind=synthetic,
// source=simulator) có chữ ký Ed25519 của một khoá trong configs/privacy_trust.yaml
// và SHA-256 khớp file - cùng quy tắc với privacy/marker.py (F8, F9). Video thật dù
// đã che cũng không lên trang tĩnh: trang này không có phân quyền.
const clip = path.join(ROOT, 'docs/assets/demo_overlay.mp4');
function trustedKeys() {
  const keys = {};
  try {
    const text = fs.readFileSync(path.join(ROOT, 'configs/privacy_trust.yaml'), 'utf-8');
    // Mỗi mục: "- id: <16 hex>" ... "public_key: <64 hex>" ... (tuỳ chọn) "revoked: true"
    for (const block of text.split(/\n\s*-\s+/).slice(1)) {
      const pub = (block.match(/public_key:\s*['"]?([0-9a-f]{64})/) || [])[1];
      if (!pub || /^\s*revoked:\s*true\s*$/m.test(block)) continue;
      const id = crypto.createHash('sha256').update(Buffer.from(pub, 'hex')).digest('hex').slice(0, 16);
      keys[id] = pub;
    }
  } catch { /* không có file tin cậy => không khoá nào => không video nào */ }
  return keys;
}
function servable(video) {
  try {
    const meta = JSON.parse(fs.readFileSync(video + '.privacy.json', 'utf-8'));
    if (meta.kind !== 'synthetic' || meta.source !== 'simulator') return false;
    const sha = crypto.createHash('sha256').update(fs.readFileSync(video)).digest('hex');
    if (sha !== meta.sha256 || !meta.sig || !meta.key_id) return false;
    const pub = trustedKeys()[meta.key_id];
    if (!pub) return false;
    const key = crypto.createPublicKey({
      key: { kty: 'OKP', crv: 'Ed25519', x: Buffer.from(pub, 'hex').toString('base64url') },
      format: 'jwk',
    });
    const payload = ['saferoad-privacy-marker/v1', `sha256=${meta.sha256}`, `kind=${meta.kind}`,
      `source=${meta.source}`, `created=${meta.created}`, `key=${meta.key_id}`].join('\n');
    return crypto.verify(null, Buffer.from(payload, 'utf-8'), key, Buffer.from(meta.sig, 'hex'));
  } catch { return false; }
}
const hasVideo = fs.existsSync(clip) && servable(clip);
if (fs.existsSync(clip) && !hasVideo) {
  console.warn('! Bỏ qua demo_overlay.mp4: không có dấu mô phỏng có chữ ký hợp lệ khớp file.');
}
if (hasVideo) fs.copyFileSync(clip, path.join(DATA, 'video.mp4'));

write('summary.json', {
  summary: pubSummary(results.summary || {}),
  restricted: true,
  site: results.site || yamlString(cfgText, 'name', ''),
  site_short: yamlString(cfgText, 'short_name', ''),
  thresholds: {
    ttc: yamlNumber(cfgText, 'ttc_threshold', 3.0),
    pet: yamlNumber(cfgText, 'pet_threshold', 1.5),
    severe_ttc: 1.5,
  },
  has_video: hasVideo,
});

// Trang tĩnh là trang CÔNG KHAI, không đăng nhập: chỉ xuất số liệu GỘP giống hệt
// điều máy chủ trả cho người chưa đăng nhập (F10) - không danh sách sự kiện, không
// frame/toạ độ ảnh/mã track, không bảng hành vi theo xe. Bảng gộp do Python tính
// (saferoad public-view -> data/outputs/public_view.json) và phải khớp SHA-256 của
// results.json; thiếu hoặc lệch thì trang tĩnh không có số liệu sự kiện nào.
const resultsSha = crypto.createHash('sha256')
  .update(fs.readFileSync(path.join(ROOT, 'data/outputs/results.json'))).digest('hex');
let pub = null;
try {
  const pv = read('data/outputs/public_view.json');
  if (pv.source_sha256 === resultsSha) pub = pv;
} catch { /* chưa có file */ }
if (!pub) {
  console.warn('! data/outputs/public_view.json thiếu hoặc không khớp results.json - chạy:\n' +
               '    python -m saferoad public-view --results data/outputs/results.json');
  pub = { k: 5, window_s: 900, grid_m: 10, total_events: 0, hidden_events: 0, buckets: [],
          timeline: [], by_type: {}, behavior_counts: {},
          risk_map: { cells: [], hotspots: [], bounds: null } };
}
const events = [];
write('events.json', { events, count: 0, restricted: true, public: pub });
write('riskmap.json', { ...pub.risk_map, restricted: true });
write('timeline.json', { timeline: pub.timeline, restricted: true, window_s: pub.window_s, k: pub.k });
write('behaviors.json', { behaviors: [], restricted: true, counts: pub.behavior_counts });

// Gộp đúng như endpoint /api/evaluation của máy chủ: mô phỏng + lưới điều kiện +
// dữ liệu thật + hiệu chuẩn, để trang tĩnh và dashboard chạy thật hiện cùng số.
const opt = (p) => fs.existsSync(path.join(ROOT, p)) ? read(p) : null;
const evalMain = opt('data/outputs/evaluation.json');
const real = {};
for (const [k, p] of [['street', 'data/outputs/evaluation_street.json'],
                      ['street_pretrained_test', 'data/outputs/evaluation_street_pretrained_test.json'],
                      ['street_finetuned_test', 'data/outputs/evaluation_street_finetuned_test.json'],
                      ['mvti', 'data/outputs/evaluation_real.json'],
                      ['mvti_pretrained_test', 'data/outputs/evaluation_mvti_pretrained_test.json'],
                      ['mvti_finetuned_test', 'data/outputs/evaluation_mvti_finetuned_test.json']]) {
  const v = opt(p);
  if (v) real[k] = v;
}
write('evaluation.json', evalMain
  ? { available: true, ...evalMain, grid: opt('data/outputs/evaluation_grid.json'), real,
      calibration_street: opt('data/outputs/calibration_street.json') }
  : { available: false });

// Trang giao diện: bật chế độ tĩnh và gắn dòng ghi chú để người xem biết đây là
// dữ liệu tính sẵn, không phải camera đang chạy.
const s = results.summary || {};
const note =
  `Trang tĩnh: dữ liệu tính sẵn từ video mô phỏng ` +
  `${Math.round(s.duration_s || 0)} giây (${s.n_frames || 0} khung hình). ` +
  `Bản chạy thật (tải video lên, máy chủ chạy YOLO + toàn bộ pipeline) nằm ở ` +
  `Hugging Face Spaces - xem README.`;
let html = fs.readFileSync(
  path.join(ROOT, 'src/saferoad/dashboard/static/index.html'), 'utf-8');
html = html.replace('<script>',
  '<script>window.SAFEROAD_STATIC = true;</script>\n<script>');
html = html.replace('<main class="main">',
  '<main class="main">\n    <div class="static-note" style="margin:0 0 12px;padding:8px 12px;' +
  'border:1px solid #334155;border-radius:8px;font-size:13px;color:#cbd5e1;' +
  `background:#0f172a">${note}</div>`);
fs.writeFileSync(path.join(OUT, 'index.html'), html);

const files = fs.readdirSync(DATA);
console.log(`✓ ${path.relative(ROOT, OUT)}/ - index.html + data/{${files.join(', ')}}`);
console.log(`  ${pub.total_events} sự kiện (chỉ số liệu gộp, ${pub.buckets.length} ô) · video minh hoạ: ${hasVideo ? 'có' : 'không'}`);
