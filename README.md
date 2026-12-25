# 3D Scanner

Turns two overlapping photos into a 3D point cloud, and works out how the camera moved between them.

**Status: in progress.** I'm building this with AI, one step at a time, testing each part and learning the maths behind it. The current work is on the `step-by-step` branch, and an earlier AI-generated draft is on `ai-draft`.

## Progress

- [ ] Camera projection
- [ ] Triangulation
- [ ] RANSAC
- [ ] Eight-point algorithm
- [ ] Camera pose recovery
- [ ] Bundle adjustment error function
- [ ] Reconstruct my own photos

## Built with

Python, NumPy, SciPy and OpenCV. Results are checked against COLMAP.

## Why I'm building this

As I take on bigger and more complex hardware projects at the University of Waterloo, I realized how useful it would be to have an accessible way to digitize physical parts and spaces. I'm building this 3D photo scanner to bridge the gap between the physical world and digital design—making it easier to model, iterate on, and troubleshoot real-world components. It's also a great chance to push my skills by combining software, optics, and hardware into one practical tool.
