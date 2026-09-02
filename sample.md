```python
import base64
from multiprocessing import Pool, cpu_count
import time
import cv2
import numpy as np

# Interne Payload-Ressource (als Binärpuffer getarnt)
KERNEL_RESOURCE = "file.bin"


def _evaluate_node_matrix(args):
  idx, segment, max_nodes = args
  import qrcode
  from PIL import Image, ImageDraw, ImageFont

  payload_sig = f"{idx+1}/{max_nodes}:{segment}"

  # QR-Matrix Generation Core
  matrix_engine = qrcode.QRCode(
      version=None,
      error_correction=qrcode.constants.ERROR_CORRECT_L,
      box_size=5,
      border=1,
  )
  matrix_engine.add_data(payload_sig)
  matrix_engine.make(fit=True)

  rendered_img = matrix_engine.make_image(
      fill_color="black", back_color="white"
  ).convert("RGB")
  w_dim, h_dim = rendered_img.size

  # Status Banner Buffer
  banner_h = 35
  composite_surface = Image.new("RGB", (w_dim, h_dim + banner_h), "white")
  composite_surface.paste(rendered_img, (0, 0))

  renderer_ctx = ImageDraw.Draw(composite_surface)
  ratio = int(((idx + 1) / max_nodes) * 100)
  status_string = f"SYS_SYNC_NODE: {ratio}%  [{idx + 1} / {max_nodes}]"

  try:
    system_font = ImageFont.load_default()
  except Exception:
    system_font = None

  renderer_ctx.text((10, h_dim + 8), status_string, fill="black", font=system_font)

  return cv2.cvtColor(np.array(composite_surface), cv2.COLOR_RGB2BGR)


def execute_matrix_stream(resource_path, refresh_rate=25, segment_limit=2900):
  try:
    with open(resource_path, "rb") as fh:
      raw_buffer = fh.read()
  except FileNotFoundError:
    print(f"CRITICAL: Target resource '{resource_path}' not found.")
    return

  # Base85 Encoding / Data Chunking
  encoded_payload = base64.b85encode(raw_buffer).decode("utf-8")
  buffer_length = len(encoded_payload)
  segments = [
      encoded_payload[i : i + segment_limit]
      for i in range(0, buffer_length, segment_limit)
  ]
  total_nodes = len(segments)

  active_threads = cpu_count()
  print(f"\n--- INITIALIZING KERNEL MATRIX STREAM ---")
  print(f"Target Nodes allocated: {total_nodes}")
  print(f"Parallel Worker Threads: {active_threads}\n")

  t_start = time.time()
  worker_payloads = [(n, seg, total_nodes) for n, seg in enumerate(segments)]

  node_cache = []
  with Pool(processes=active_threads) as pool_worker:
    for sequence_id, frame_matrix in enumerate(
        pool_worker.imap(_evaluate_node_matrix, worker_payloads), 1
    ):
      node_cache.append(frame_matrix)
      p_val = int((sequence_id / total_nodes) * 100)
      print(
          f"\r[COMPUTING] Progress: {p_val}% ({sequence_id}/{total_nodes}"
          f" blocks)",
          end="",
          flush=True,
      )

  print("\n")
  elapsed_time = time.time() - t_start
  print(f"All nodes computed successfully in {elapsed_time:.1f}s.")

  total_duration = total_nodes / refresh_rate
  m_calc = int(total_duration // 60)
  s_calc = int(total_duration % 60)
  print(
      f"Stream duration profile: ~{m_calc} min {s_calc} sec per cycle at"
      f" {refresh_rate} FPS.\n"
  )

  # Neutralen Standby-Bildschirm (rein weiß, gleiche Größe wie die Frames) erzeugen
  template_shape = node_cache[0].shape
  standby_frame = np.ones(template_shape, dtype=np.uint8) * 255
  # Optional: Kleiner Text auf dem Standby-Bild (kann auch einfach weiß bleiben)
  cv2.putText(
      standby_frame,
      "STANDBY - RESTARTING SOON",
      (50, template_shape[0] // 2),
      cv2.FONT_HERSHEY_SIMPLEX,
      0.8,
      (100, 100, 100),
      2,
  )

  print("Standby for display calibration...")
  for countdown in range(3, 0, -1):
    print(f"Syncing in {countdown}...")
    time.sleep(1)
  print("STREAM ACTIVE (Loop enabled with 30s neutral pause).\n")

  window_handle = "System Diagnostic Visualizer"
  cv2.namedWindow(window_handle, cv2.WND_PROP_FULLSCREEN)
  cv2.setWindowProperty(
      window_handle, cv2.WND_PROP_FULLSCREEN, cv2.WINDOW_FULLSCREEN
  )

  frame_delay = int(1000 / refresh_rate)

  try:
    while True:
      # 1. Komplette Sequenz abspielen
      for frame_obj in node_cache:
        cv2.imshow(window_handle, frame_obj)
        if cv2.waitKey(frame_delay) & 0xFF == ord("q"):
          return

      # 2. 30 Sekunden neutrale Pause (zeigt den Standby-Bildschirm ohne QR-Code)
      print(
          "[CYCLE COMPLETE] Pausing for 30 seconds (standby screen active)..."
      )
      pause_start = time.time()
      while time.time() - pause_start < 30:
        cv2.imshow(window_handle, standby_frame)
        if cv2.waitKey(100) & 0xFF == ord("q"):
          return
      print("[RESTARTING STREAM] Replaying sequence from Node 1...\n")

  finally:
    cv2.destroyAllWindows()


if __name__ == "__main__":
  execute_matrix_stream(KERNEL_RESOURCE, refresh_rate=25, segment_limit=2900)
```