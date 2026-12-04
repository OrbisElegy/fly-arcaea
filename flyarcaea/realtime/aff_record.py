"""Archive one scrcpy session's original packets before the live decoder consumes them."""
from contextlib import ExitStack, contextmanager
from queue import SimpleQueue

from flyarcaea.live.transport import ScrcpySession


@contextmanager
def recording_session(args, audio: SimpleQueue):
    with ExitStack() as files:
        video = files.enter_context((args.out / "video.h264").open("xb"))
        video_pts = files.enter_context((args.out / "video-pts.txt").open("x", encoding="utf-8"))
        pcm = files.enter_context((args.out / "audio.pcm").open("xb"))
        audio_pts = files.enter_context((args.out / "audio-pts.txt").open("x", encoding="utf-8"))

        class RecordingSession(ScrcpySession):
            def _video_reader_loop(self):
                # The parent creates this instance's bounded pipeline before starting its readers.
                feed = self._video_pipeline.feed

                def write_packet(packet):
                    video.write(packet.data)
                    video_pts.write(f"{packet.pts_us} {len(packet.data)} {int(packet.config)} {int(packet.keyframe)}\n")
                    feed(packet)

                self._video_pipeline.feed = write_packet
                super()._video_reader_loop()

            def _audio_reader_loop(self):
                publish = self.grabber.publish_audio

                def write_chunk(chunk):
                    pcm.write(chunk.data)
                    audio_pts.write(f"{chunk.pts_us} {len(chunk.data)} {chunk.received_ns}\n")
                    audio.put(chunk)
                    publish(chunk)

                self.grabber.publish_audio = write_chunk
                super()._audio_reader_loop()

        with RecordingSession.start(args.serial, args.server, adb=args.adb, control=True,
                                    require_audio=True, max_fps=60, max_size=1280,
                                    video_bit_rate=args.bit_rate, decoder="pyav",
                                    queue_size=16, pixel_format="rgb24") as session:
            yield session
