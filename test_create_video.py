from moviepy.editor import ColorClip
clip = ColorClip(size=(200,200), color=(255,128,0)).set_duration(1)
clip.write_videofile("test_video.mp4", fps=10, codec="libx264", audio=False, verbose=False, logger=None)
