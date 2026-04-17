import sys
import mediapipe

print("Python executable:")
print(sys.executable)

print("\nMediaPipe module file:")
print(mediapipe.__file__)

print("\nDoes mediapipe have 'solutions'?")
print(hasattr(mediapipe, "solutions"))

print("\nAttributes in mediapipe:")
print(dir(mediapipe))
