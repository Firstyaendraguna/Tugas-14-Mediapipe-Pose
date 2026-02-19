import cv2
import mediapipe as mp

def initialize_system(cam_index=0):
    mp_pose_lib = mp.solutions.pose
    pose_detector = mp_pose_lib.Pose()
    drawer = mp.solutions.drawing_utils
    camera = cv2.VideoCapture(cam_index)
    return pose_detector, drawer, mp_pose_lib, camera


def get_pixel_coordinate(landmark, width, height):
    return (int(landmark.x * width), int(landmark.y * height))


def main():
    detector, draw_util, pose_lib, cam = initialize_system()

    while cam.isOpened():
        ret, frame = cam.read()
        if not ret:
            break

        frame = cv2.flip(frame, 1)
        rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        output = detector.process(rgb)

        if output.pose_landmarks:
            draw_util.draw_landmarks(
                frame,
                output.pose_landmarks,
                pose_lib.POSE_CONNECTIONS
            )

            landmarks = output.pose_landmarks.landmark
            h, w, _ = frame.shape

            # Ambil koordinat bahu & pergelangan
            left_shoulder = get_pixel_coordinate(landmarks[11], w, h)
            right_shoulder = get_pixel_coordinate(landmarks[12], w, h)
            left_wrist = get_pixel_coordinate(landmarks[15], w, h)
            right_wrist = get_pixel_coordinate(landmarks[16], w, h)

            # Tandai titik
            for point in [left_shoulder, right_shoulder, left_wrist, right_wrist]:
                cv2.circle(frame, point, 12, (150, 150, 150), -1)

            # Logika kontrol posisi tangan
            if left_wrist[1] < left_shoulder[1]:
                cv2.putText(frame,
                            "Right Hand Up",
                            (40, 70),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (0, 255, 255),
                            2)

            if right_wrist[1] < right_shoulder[1]:
                cv2.putText(frame,
                            "Left Hand Up",
                            (40, 120),
                            cv2.FONT_HERSHEY_SIMPLEX,
                            1,
                            (255, 255, 0),
                            2)

        cv2.imshow("Pose Control System", frame)

        if cv2.waitKey(1) & 0xFF == 27:  # ESC untuk keluar
            break

    cam.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()