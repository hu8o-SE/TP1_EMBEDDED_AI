# Hugo PICARD & Teddy SAINT-GERMAIN
import cv2 as cv
import numpy as np
import imutils


cap = cv.VideoCapture(0) # on ouvre la webcam pour commencer l'enregistrement en temps réel

# Si le webcam ne s'ouvre pas on affiche un message d'erreur et on quitte
if not cap.isOpened():
    print("Impossible d'ouvrir la webcam")
    exit()

#On vient ici définir les parms pour la détection de mouvement donc on supprime l'arrière plan qui lui n'est pas en 
# mouvement
backSous = cv.createBackgroundSubtractorMOG2(
    history=500,
    varThreshold=50,
    detectShadows=True
)


# Plage de couleur HSV pour la balle de tennis jaune-vert (volontairment large pour éviter de rater la balle)

lower_color = np.array([25, 50, 60], dtype=np.uint8)    # borne basse (H, S, V)
upper_color = np.array([85, 255, 255], dtype=np.uint8)  # borne haute

# Kernels morphologiques pour le nettoyage des masques
kernel_motion = np.ones((3, 3), np.uint8)
kernel_ball   = np.ones((7, 7), np.uint8)

# Boucle principale
	# tant que la webcam est ouverte on lit les images sinon on break la boucle
while True:
    ret, frame = cap.read()
    if not ret:
        break

    # Miroir horizontal (évite d'avoir les images inversées)
    frame = cv.flip(frame, 1)

    # c'est la partie detection de mouvment 
    front_mask = backSous.apply(frame)# on applique le substracteur de fond pour obtenir le masque de premier plan

## -------- Partie génèrée par IA ----------- ##
    # Binarisation + petit nettoyage pour enlever le bruit
    _, fg_mask_bin = cv.threshold(front_mask, 200, 255, cv.THRESH_BINARY)
    fg_mask_bin = cv.morphologyEx(fg_mask_bin, cv.MORPH_OPEN,  kernel_motion, iterations=1)
    fg_mask_bin = cv.morphologyEx(fg_mask_bin, cv.MORPH_DILATE, kernel_motion, iterations=2)
## -------- FIN de la partie génèrée par IA ----------- ##


    # Segmentation de la couleur en HSV
    # pour obtenir la balle de tennis
  
    hsv = cv.cvtColor(frame, cv.COLOR_BGR2HSV)
    color_mask = cv.inRange(hsv, lower_color, upper_color)

    
    # intersection des deux masques
    # on garde les pixels qui bougent
    # ET qui ont la bonne couleur

    comb_mask = cv.bitwise_and(color_mask, color_mask, mask=fg_mask_bin)

    # filtrage morphologique
    # ouverture pour enlever le bruit
    # puis closing pour reboucher la balle
    mask_open  = cv.morphologyEx(comb_mask, cv.MORPH_OPEN,  kernel_ball)
    clean_mask = cv.morphologyEx(mask_open,   cv.MORPH_CLOSE, kernel_ball)

    # Image où seule la balle est visible
    result = cv.bitwise_and(frame, frame, mask=clean_mask)

    # detection des contours sur le masque nettoyé et centre de la balle
    cnts = cv.findContours(clean_mask.copy(), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
    cnts = imutils.grab_contours(cnts)

    # Image des bords pour une visualisation claire (Canny)
    gray  = cv.cvtColor(frame, cv.COLOR_BGR2GRAY)
    edges = cv.Canny(gray, threshold1=50, threshold2=150)
    backtorgb = cv.cvtColor(edges, cv.COLOR_GRAY2BGR)

    if len(cnts) > 0:
        # On prend le plus grand contour (normalement la balle)
        c = max(cnts, key=cv.contourArea)

        # On ignore les zones trop petites (parasites-bruit)
        if cv.contourArea(c) > 800:
            # Moments d'image pour calculer le centre
            M = cv.moments(c)
            if M["m00"] != 0:
                cX = int(M["m10"] / M["m00"])
                cY = int(M["m01"] / M["m00"])

                # On dessine le contour et le centre
                cv.drawContours(backtorgb, [c], -1, (255, 255, 0), 2)
                cv.circle(backtorgb, (cX, cY), 7, (255, 0, 255), -1)
                cv.putText(backtorgb, "center", (cX - 20, cY - 20),
                           cv.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 2)

    # 6) affichage des différentes étapes
    cv.imshow('Image originale', frame)
    cv.imshow('Mouvement (masque)', fg_mask_bin)
    cv.imshow('Masque balle (couleur + mouvement)', clean_mask)
    cv.imshow('Balle isolee', result)
    cv.imshow('Contours + centre (Canny)', backtorgb)

    # Échap pour quitter
    k = cv.waitKey(5) & 0xFF
    if k == 27:
        break

cap.release()
cv.destroyAllWindows()
