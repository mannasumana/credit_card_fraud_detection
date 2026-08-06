/* Demo-only interaction for the static interface. */
lucide.createIcons();

const chart = document.querySelector("#activityChart");
const context = chart.getContext("2d");

function drawChart() {
  const ratio = window.devicePixelRatio || 1;
  const width = chart.clientWidth;
  const height = chart.clientHeight;
  chart.width = width * ratio;
  chart.height = height * ratio;
  context.scale(ratio, ratio);
  context.clearRect(0, 0, width, height);
  const data = [62, 74, 67, 85, 78, 94, 89];
  const alerts = [12, 19, 15, 22, 20, 29, 25];
  const labels = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
  const pad = { top: 12, right: 10, bottom: 28, left: 2 };
  const availableWidth = width - pad.left - pad.right;
  const availableHeight = height - pad.top - pad.bottom;
  context.font = '11px "DM Sans"';
  context.textAlign = "center";
  for (let i = 0; i < 4; i += 1) {
    const y = pad.top + (availableHeight / 3) * i;
    context.strokeStyle = "#e5ebec";
    context.lineWidth = 1;
    context.beginPath(); context.moveTo(pad.left, y); context.lineTo(width - pad.right, y); context.stroke();
  }
  const points = data.map((value, index) => ({ x: pad.left + (availableWidth / 6) * index, y: pad.top + availableHeight - (value / 100) * availableHeight }));
  context.beginPath(); context.moveTo(points[0].x, pad.top + availableHeight); points.forEach((point) => context.lineTo(point.x, point.y)); context.lineTo(points[6].x, pad.top + availableHeight); context.closePath(); context.fillStyle = "#d9eee9"; context.fill();
  context.beginPath(); points.forEach((point, index) => index ? context.lineTo(point.x, point.y) : context.moveTo(point.x, point.y)); context.strokeStyle = "#0e766e"; context.lineWidth = 2.5; context.stroke();
  alerts.forEach((value, index) => { const x = points[index].x; const y = pad.top + availableHeight - (value / 100) * availableHeight; context.beginPath(); context.arc(x, y, 3.2, 0, Math.PI * 2); context.fillStyle = "#e0a02a"; context.fill(); });
  labels.forEach((label, index) => { context.fillStyle = "#68757e"; context.fillText(label, points[index].x, height - 7); });
}

drawChart();
window.addEventListener("resize", drawChart);

document.querySelector("#riskForm").addEventListener("submit", (event) => {
  event.preventDefault();
  const amount = Number(document.querySelector("#amount").value);
  const hour = Number(document.querySelector("#hour").value);
  const velocity = Number(document.querySelector("#velocity").value);
  const age = Number(document.querySelector("#accountAge").value);
  const cardPresent = document.querySelector("#cardPresent").checked;
  const overnight = hour < 6 || hour > 22 ? 15 : 0;
  const amountRisk = Math.min(28, Math.log10(Math.max(amount, 1)) * 9);
  const velocityRisk = Math.min(32, velocity * 4);
  const ageRisk = age < 14 ? 20 : age < 60 ? 8 : 0;
  const score = Math.round(Math.min(99, 8 + amountRisk + velocityRisk + ageRisk + overnight + (cardPresent ? 0 : 11)));
  const badge = document.querySelector("#riskBadge");
  const progress = document.querySelector("#riskProgress");
  const explanation = document.querySelector("#riskExplanation");
  document.querySelector("#riskScore").textContent = score;
  progress.style.width = `${score}%`;
  if (score >= 65) { badge.textContent = "High risk"; badge.className = "risk-badge high"; progress.style.background = "#d4605b"; explanation.textContent = "Several transaction signals warrant manual review before approval."; }
  else if (score >= 35) { badge.textContent = "Needs review"; badge.className = "risk-badge medium"; progress.style.background = "#e3b443"; explanation.textContent = "This transaction shows moderate risk and should be checked against account context."; }
  else { badge.textContent = "Low risk"; badge.className = "risk-badge low"; progress.style.background = "#0e766e"; explanation.textContent = "The current signals do not indicate an elevated risk pattern."; }
});
