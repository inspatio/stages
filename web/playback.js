// Absolute-time scheduling prevents downloads/render time from slowing playback.
export class PlaybackClock {
  constructor(now = () => performance.now()) {
    this.now = now; this.times = []; this.duration = 0; this.speed = 1;
    this.position = 0; this.started = 0; this.running = false;
  }
  configure(info, count) {
    this.running = false; this.position = 0;
    const valid = info?.frame_times?.length === count && info.frame_times.every((v, i, a) => Number.isFinite(v) && v >= 0 && (!i || v > a[i - 1])) && info.duration > (info.frame_times.at(-1) ?? 0);
    this.times = valid ? info.frame_times : Array.from({length:count}, (_, i) => i / 12);
    this.duration = valid ? info.duration : count / 12;
    this.speed = valid && info.default_speed > 0 ? info.default_speed : 1;
  }
  time() {
    if (!this.duration) return 0;
    return (this.position + (this.running ? (this.now() - this.started) / 1000 * this.speed : 0)) % this.duration;
  }
  frame() {
    const time = this.time(); let low = 0, high = this.times.length;
    while (low < high) { const mid = (low + high) >>> 1; if (this.times[mid] <= time) low = mid + 1; else high = mid; }
    return Math.max(0, low - 1);
  }
  play() { if (!this.running) { this.started = this.now(); this.running = true; } }
  pause() { this.position = this.time(); this.running = false; }
  seek(index) { this.position = this.times[index] ?? 0; this.started = this.now(); }
  setSpeed(value) {
    if (!Number.isFinite(value) || value <= 0) return false;
    this.position = this.time(); this.started = this.now(); this.speed = value; return true;
  }
}
