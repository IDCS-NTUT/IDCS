/* The scalar stepping loop in stage_backlash_inertia.py. Keep its evaluation order. */
#include <math.h>
#include <stddef.h>

static double contact(double p0, double p1, double stiffness, double damping, double *drag)
{
    if (p0 <= 0.0 && p1 <= 0.0) {
        *drag = 0.0;
        return 0.0;
    }
    double fraction, penetration;
    if (p0 >= 0.0 && p1 >= 0.0) {
        fraction = 1.0;
        penetration = (p0 + p1) / 2.0;
    } else {
        double depth = p1 > p0 ? p1 : p0;
        fraction = depth / fabs(p1 - p0);
        penetration = depth / 2.0;
    }
    *drag = fraction * damping;
    return fraction * stiffness * penetration;
}

#ifdef _WIN32
__declspec(dllexport)
#endif
void stage_integrate(const double *motor, size_t count, double dt, double width,
                     double stiffness, double damping, double viscous, double coulomb,
                     double log_ratio, double a_load, const size_t *starts, const double *displacements,
                     const double *rates, size_t reset_count, double *angle, double *rate)
{
    double half = width / 2.0;
    double scale = exp(log_ratio / 4.0);
    double squared_scale = scale * scale;
    double positive_stiffness = stiffness * squared_scale;
    double negative_stiffness = stiffness / squared_scale;
    double positive_damping = damping * scale;
    double negative_damping = damping / scale;
    double pos = 0.0, vel = 0.0, previous = 0.0;
    size_t reset = 0;
    for (size_t i = 0; i < count; ++i) {
        double current = motor[i];
        if (reset < reset_count && i == starts[reset]) {
            angle[i] = pos = current + displacements[reset];
            rate[i] = vel = rates[reset++];
            previous = current;
            continue;
        }
        double motor_rate = (current - previous) / dt;
        double rel0 = previous - pos;
        double rel1 = current - (pos + dt * vel);
        double spring, contact_drag;
        if (width == 0.0 && log_ratio == 0.0) {
            spring = stiffness * (rel0 + rel1) / 2.0;
            contact_drag = damping;
        } else {
            double positive, negative;
            double push = contact(rel0 - half, rel1 - half, positive_stiffness, positive_damping, &positive);
            double pull = contact(-rel0 - half, -rel1 - half, negative_stiffness, negative_damping, &negative);
            spring = push - pull;
            contact_drag = positive + negative;
        }
        double drag = (viscous + contact_drag) * dt / 2.0;
        double momentum = vel * (1.0 - drag) + dt * (spring + contact_drag * motor_rate + a_load);
        double impulse = fabs(momentum) - coulomb * dt;
        double new_vel = copysign(impulse < 0.0 ? 0.0 : impulse, momentum) / (1.0 + drag);
        pos += dt * (vel + new_vel) / 2.0;
        angle[i] = pos;
        rate[i] = new_vel;
        vel = new_vel;
        previous = current;
    }
}
