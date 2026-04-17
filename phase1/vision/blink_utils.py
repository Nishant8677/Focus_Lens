class BlinkDetector:
    def __init__(self, ear_threshold=0.22, min_frames_closed=2):
        self.ear_threshold = ear_threshold
        self.min_frames_closed = min_frames_closed

        self.closed_frames = 0
        self.total_blinks = 0
        self.blink_durations = []

    def update(self, ear):
        blink_detected = False
        blink_duration = 0

        if ear < self.ear_threshold:
            self.closed_frames += 1
        else:
            if self.closed_frames >= self.min_frames_closed:
                self.total_blinks += 1
                blink_detected = True
                blink_duration = self.closed_frames
                self.blink_durations.append(self.closed_frames)

            self.closed_frames = 0

        return blink_detected, blink_duration
