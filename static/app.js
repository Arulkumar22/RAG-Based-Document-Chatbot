const uploadForm = document.getElementById("upload-form");
const chatForm = document.getElementById("chat-form");

uploadForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const file = document.getElementById("file").files[0];
  if (!file) return;

  const data = new FormData();
  data.append("file", file);
  const output = document.getElementById("upload-result");
  output.textContent = "Uploading, extracting text, creating embeddings and indexing...";

  try {
    const response = await fetch("/api/documents/upload", { method: "POST", body: data });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Upload failed");
    output.textContent = `Document ID: ${payload.document_id}\nFile: ${payload.filename}\nChunks indexed: ${payload.chunks_indexed}`;
  } catch (error) { output.textContent = error.message; }
});

chatForm.addEventListener("submit", async (event) => {
  event.preventDefault();
  const answer = document.getElementById("answer");
  const citations = document.getElementById("citations");
  answer.textContent = "Searching your local knowledge base...";
  citations.innerHTML = "";

  try {
    const response = await fetch("/api/chat", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: document.getElementById("question").value }),
    });
    const payload = await response.json();
    if (!response.ok) throw new Error(payload.detail || "Chat failed");
    answer.textContent = payload.answer;
    if (!payload.citations.length) { citations.textContent = "No citations returned."; return; }
    for (const item of payload.citations) {
      const div = document.createElement("div");
      div.className = "citation";
      div.textContent = `${item.source_id} — ${item.source}` + (item.page !== null ? `, page ${item.page + 1}` : "");
      citations.appendChild(div);
    }
  } catch (error) { answer.textContent = error.message; }
});
