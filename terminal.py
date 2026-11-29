"""Terminal labels shared by the two demo modes."""


def show_summary(preparation, seconds, wire_bytes, input_tokens, *, communication="Total communication"):
    preparation_text = "Unavailable for this pool" if preparation is None else f"{preparation:.2f} s"
    print(f"Material preparation  {preparation_text}", flush=True)
    print(f"Online latency  {seconds:.2f} s | {seconds / input_tokens:.2f} s/token", flush=True)
    print(f"{communication}  {wire_bytes / 1_000_000:,.2f} MB | "
          f"{wire_bytes / (1_000_000 * input_tokens):,.2f} MB/token", flush=True)
