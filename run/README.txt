ROBOT DRIVER

1. Unzip the whole folder (right-click the zip, then "Extract All").
2. Double-click "Drive the robot.bat".
   Windows may say it protected your PC, because the file came from the
   internet. Choose "More info", then "Run anyway".
3. The first start downloads the simulator and takes a few minutes.
   After that it opens right away and works without internet.

The keys are listed in the window. W A S D drives, Tab changes robot.

Tripp (the three-legged robot):
  B   Chicken Dance (press W A S or D to stop it)
  K   knock it over; it gets back up by itself
  F   give it a gentle shove

New brains: put the .npz file you downloaded from Colab in this folder.
"starter_brain.npz" is a ready-trained brain for the robot dog, made by Google DeepMind.

To remove everything, delete this folder.

TRIPP ON ITS OWN

Double-click "Let Tripp explore.bat". No keys needed: Tripp picks what to do
in a room with a ball, boxes, a mug, a chair, a toy car and a dance mat.
The walking, getting up, dancing and ball pushing are trained. Choosing where to go is
programmed rules. It has a simulated distance sensor (V shows its beams);
for small toys it is told where they are by the simulator.

TRIPP IN TOWN

Double-click "Let Tripp explore town.bat". Tripp walks between shops and streets
among cars and people, and waits at the lights. Getting round things is a trained
steering brain (tripod_street.npz); picking places and obeying the lights are
programmed rules. It still bumps into people and walls now and then.

Licences: the robot dog comes from MuJoCo Playground (Apache 2.0) and
MuJoCo Menagerie (Unitree Go1 model, BSD 3-Clause). See LICENSES.txt.
