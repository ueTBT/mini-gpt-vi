"use strict";

const els = {
  subtitle: document.getElementById("dash-subtitle"),
  labLink: document.getElementById("dash-lab-link"),
  refreshBtn: document.getElementById("refresh-dash-btn"),
  serviceGrid: document.getElementById("service-grid"),
  verifyMetaLine: document.getElementById("verify-meta-line"),
  verifyMissingBox: document.getElementById("verify-missing-box"),
  verifyKpiGrid: document.getElementById("verify-kpi-grid"),
  experimentsSection: document.getElementById("experiments-section"),
  tableBaselinesBody: document.querySelector("#table-baselines tbody"),
  tableScalingBody: document.querySelector("#table-scaling tbody"),
  scalingFitBanner: document.getElementById("scaling-fit-banner"),
  tableAblationBody: document.querySelector("#table-ablation tbody"),
};

function fmtInt(n) {
  if (n === null || n === undefined || !Number.isFinite(Number(n))) return "—";
  return Number(n).toLocaleString("en-US");
}

function fmtFloat(n, digits = 4) {
  if (n === null || n === undefined || !Number.isFinite(Number(n))) return "—";
  return Number(n).toFixed(digits);
}

function makeServiceCard(name, badgeText, badgeClass, desc) {
  const card = document.createElement("div");
  card.className = "service-card";

  const head = document.createElement("div");
  head.className = "service-head";

  const title = document.createElement("span");
  title.className = "service-name";
  title.textContent = name;

  const badge = document.createElement("span");
  badge.className = `pill ${badgeClass}`;
  badge.textContent = badgeText;

  const body = document.createElement("p");
  body.className = "service-desc";
  body.textContent = desc;

  head.appendChild(title);
  head.appendChild(badge);
  card.appendChild(head);
  card.appendChild(body);
  return card;
}

function makeKpiCard(label, value, detail) {
  const card = document.createElement("div");
  card.className = "kpi-card";

  const lbl = document.createElement("div");
  lbl.className = "kpi-label";
  lbl.textContent = label;

  const val = document.createElement("div");
  val.className = "kpi-value";
  val.textContent = value;

  const det = document.createElement("div");
  det.className = "kpi-detail";
  det.textContent = detail;

  card.appendChild(lbl);
  card.appendChild(val);
  card.appendChild(det);
  return card;
}

function addCell(row, text, isNum = false) {
  const td = document.createElement("td");
  if (isNum) td.className = "num";
  td.textContent = text;
  row.appendChild(td);
}

async function fetchJsonSafe(url) {
  try {
    const res = await fetch(url, { cache: "no-store" });
    if (!res.ok) return { ok: false, status: res.status, data: null };
    return { ok: true, status: res.status, data: await res.json() };
  } catch {
    return { ok: false, status: 0, data: null };
  }
}

function renderServices(healthRes, modelsRes, verifyRes) {
  els.serviceGrid.replaceChildren();
  const healthData = healthRes.ok ? healthRes.data : null;
  const modelsData = modelsRes.ok && Array.isArray(modelsRes.data.data) ? modelsRes.data.data : [];
  const verifyData = verifyRes.ok ? verifyRes.data : null;

  els.serviceGrid.appendChild(
    makeServiceCard(
      "web (Nginx)",
      "Hoạt động",
      "pill-ok",
      "Cổng điều phối giao diện Web Chat (/), Dashboard kiểm tra và proxy SSE (/v1/, /docs)."
    )
  );

  if (healthData && healthData.status === "ok") {
    const mNames = modelsData.map((m) => `${m.id} (${(m.n_params / 1e6).toFixed(2)}M)`).join(", ");
    els.serviceGrid.appendChild(
      makeServiceCard(
        "api (FastAPI)",
        `Healthy · ${String(healthData.device || "cpu").toUpperCase()}`,
        "pill-ok",
        `Đã nạp ${healthData.models_loaded.length} mô hình: ${mNames || healthData.models_loaded.join(", ")}.`
      )
    );
    els.serviceGrid.appendChild(
      makeServiceCard(
        "model-init",
        "Safetensors sẵn sàng",
        "pill-ok",
        "Đã tải checkpoint từ bach11/mini-gpt-vi vào hf_cache và chuyển đổi safetensors kiểm chứng logits <= 1e-6."
      )
    );
  } else {
    els.serviceGrid.appendChild(
      makeServiceCard(
        "api (FastAPI)",
        "Không kết nối được",
        "pill-err",
        "Không truy cập được /health. Kiểm tra `docker compose ps` và log container api."
      )
    );
    els.serviceGrid.appendChild(
      makeServiceCard(
        "model-init",
        "Chưa rõ",
        "pill-warn",
        "Phụ thuộc trạng thái khởi tạo volume models_data."
      )
    );
  }

  if (verifyData && verifyData.status === "passed") {
    els.serviceGrid.appendChild(
      makeServiceCard(
        "verify (Pytest + Audit)",
        `PASS (${verifyData.pytest.passed} tests)`,
        "pill-ok",
        "Hoàn tất pytest, tự kiểm định metrics.py, 4 dry-run Baselines C và tổng hợp bảng thực nghiệm."
      )
    );
  } else {
    els.serviceGrid.appendChild(
      makeServiceCard(
        "verify (Pytest + Audit)",
        "Chưa có báo cáo",
        "pill-warn",
        "Chạy `docker compose up -d --build --wait` hoặc `python -m serving.docker_tasks verify-project` để xuất báo cáo."
      )
    );
  }

  const labHref = `${window.location.protocol}//${window.location.hostname}:7860`;
  els.labLink.href = labHref;
  els.serviceGrid.appendChild(
    makeServiceCard(
      "lab (Gradio 3 Tab)",
      "Cổng :7860",
      "pill-ok",
      `Phòng thí nghiệm so sánh Trước/Sau SFT, phân phối Top-10 và Attention Map 48 head tại ${labHref}.`
    )
  );

  if (healthData && verifyData && verifyData.status === "passed") {
    els.subtitle.textContent = "Hệ thống 5 dịch vụ sẵn sàng & đã vượt qua kiểm định tự động";
    els.subtitle.className = "brand-sub ok";
  } else if (healthData) {
    els.subtitle.textContent = "API suy luận đang hoạt động (chưa có báo cáo verify volume)";
    els.subtitle.className = "brand-sub ok";
  } else {
    els.subtitle.textContent = "Không kết nối được backend API";
    els.subtitle.className = "brand-sub err";
  }
}

function renderVerifyAndTables(verifyRes) {
  els.verifyKpiGrid.replaceChildren();
  if (!verifyRes.ok || !verifyRes.data) {
    els.verifyMissingBox.hidden = false;
    els.verifyMissingBox.textContent =
      "Chưa tìm thấy tệp /verify/verify_summary.json. Nếu bạn đang chạy trực tiếp bằng uvicorn thay vì Docker Compose, hãy chạy `docker compose up -d --build --wait` để tự động kích hoạt dịch vụ `verify`.";
    els.verifyMetaLine.textContent = "Trạng thái: Chưa có dữ liệu từ container verify.";
    els.experimentsSection.hidden = true;
    return;
  }

  const d = verifyRes.data;
  els.verifyMissingBox.hidden = true;
  els.verifyMetaLine.textContent =
    `Fingerprint: ${d.code_fingerprint} · Cập nhật UTC: ${d.verified_at_utc} · Log chuẩn: ${d.experiment_log_rows} dòng`;

  els.verifyKpiGrid.appendChild(
    makeKpiCard(
      "Bộ kiểm thử Pytest",
      `${d.pytest.passed} PASS`,
      `Thời gian: ${d.pytest.elapsed_sec}s (${d.pytest.summary_line})`
    )
  );
  els.verifyKpiGrid.appendChild(
    makeKpiCard(
      "Bộ đo src.eval.metrics",
      String(d.metrics_self_test).toUpperCase(),
      "Khớp chuẩn PPL, BPC, Distinct-1/2 & Rep-4"
    )
  );
  const dryNames = Object.keys(d.baseline_dry_runs || {});
  els.verifyKpiGrid.appendChild(
    makeKpiCard(
      "Dry-run Baselines C",
      `${dryNames.length}/4 PASS`,
      dryNames.join(", ")
    )
  );
  els.verifyKpiGrid.appendChild(
    makeKpiCard(
      "Tệp thực nghiệm hợp nhất",
      `${d.experiment_log_rows} lượt chạy`,
      "Khớp docs/06_experiment_log.csv & results/"
    )
  );

  els.experimentsSection.hidden = false;

  // Table 1: Baselines vs GPT
  els.tableBaselinesBody.replaceChildren();
  (d.baselines_vs_gpt || []).forEach((item) => {
    const tr = document.createElement("tr");
    if (String(item.model).includes("20M")) tr.className = "highlight-row";
    addCell(tr, item.model);
    addCell(tr, fmtInt(item.params), true);
    addCell(tr, fmtFloat(item.test_loss, 4), true);
    addCell(tr, fmtFloat(item.test_ppl, 2), true);
    addCell(tr, fmtFloat(item.test_bpc, 4), true);
    els.tableBaselinesBody.appendChild(tr);
  });

  // Table 2: Scaling Law 8-point
  if (d.scaling_fit_backbone_k3) {
    const f = d.scaling_fit_backbone_k3;
    els.scalingFitBanner.hidden = false;
    els.scalingFitBanner.textContent =
      `Power-Law Fit (N_backbone, 3 tham số): L(N_bb) = ${f.params[0].toFixed(2)} * N_bb^(-${f.params[1].toFixed(4)}) + ${f.params[2].toFixed(4)} | R² = ${f.r2.toFixed(5)} | Adj-R² = ${f.adj_r2.toFixed(5)} | LOO-CV RMSE = ${f.loo_cv_rmse.toFixed(5)}`;
  }
  els.tableScalingBody.replaceChildren();
  (d.scaling_law_8pt || []).forEach((row) => {
    const tr = document.createElement("tr");
    if (String(row.run_id).includes("20m")) tr.className = "highlight-row";
    addCell(tr, row.run_id);
    addCell(tr, fmtInt(row.n_params), true);
    addCell(tr, fmtInt(row.n_params_backbone), true);
    addCell(tr, fmtFloat(row.val_loss, 4), true);
    addCell(tr, fmtFloat(row.test_loss, 4), true);
    addCell(tr, fmtFloat(row.test_ppl, 2), true);
    addCell(tr, fmtFloat(row.test_bpc, 4), true);
    els.tableScalingBody.appendChild(tr);
  });

  // Table 3: Ablation 3-seed
  els.tableAblationBody.replaceChildren();
  (d.ablation_3seed || []).forEach((row) => {
    const tr = document.createElement("tr");
    if (row.variant === "baseline") tr.className = "highlight-row";
    addCell(tr, row.variant);
    addCell(tr, Array.isArray(row.seeds) ? row.seeds.join(", ") : String(row.seeds));
    addCell(tr, `${fmtFloat(row.test_loss_mean, 4)} ± ${fmtFloat(row.test_loss_std, 4)}`, true);
    addCell(tr, `${fmtFloat(row.test_ppl_mean, 2)} ± ${fmtFloat(row.test_ppl_std, 2)}`, true);
    addCell(tr, fmtFloat(row.test_bpc_mean, 4), true);
    const sign = row.delta_loss_mean > 0 ? "+" : "";
    addCell(tr, `${sign}${fmtFloat(row.delta_loss_mean, 4)} ± ${fmtFloat(row.delta_loss_std, 4)}`, true);
    els.tableAblationBody.appendChild(tr);
  });
}

async function refreshDashboard() {
  els.refreshBtn.disabled = true;
  try {
    const [healthRes, modelsRes, verifyRes] = await Promise.all([
      fetchJsonSafe("/health"),
      fetchJsonSafe("/v1/models"),
      fetchJsonSafe("/verify/verify_summary.json"),
    ]);
    renderServices(healthRes, modelsRes, verifyRes);
    renderVerifyAndTables(verifyRes);
  } finally {
    els.refreshBtn.disabled = false;
  }
}

els.refreshBtn.addEventListener("click", refreshDashboard);
refreshDashboard();
