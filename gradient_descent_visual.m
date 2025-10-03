function gradient_descent_visual(eta)
% GRADIENT_DESCENT_VISUAL
% Intuition-first demo of vanilla Gradient Descent on a simple 2D quadratic.
% You'll see the path of iterates over contour lines and how step size matters.

rng(0);

% ---- problem setup --------------------------------------------------------
f  = @(x,y) (x-3).^2 + 3*(y+2).^2;                          % objective
gx = @(x,y) 2*(x-3);                                         % df/dx
gy = @(x,y) 6*(y+2);                                         % df/dy
xstar = [3; -2];

% start point and hyperparams
if nargin == 0
    eta = 0.005;               % learning rate (try 0.05, 0.15, 0.25, 0.5)
end
x = [-5; 4];              % initial guess
T = 500;                   % iterations

% store trajectory
traj = zeros(2,T+1);
traj(:,1) = x;

% ---- figure: contours + live path ----------------------------------------
figure('Color','w'); clf;
% contour grid
[xg,yg] = meshgrid(linspace(-7,7,200), linspace(-7,7,200));
zg = f(xg,yg);

contour(xg,yg,zg, 30, 'LineWidth',0.75); hold on;
plot(xstar(1),xstar(2),'kp','MarkerFaceColor','y','MarkerSize',12); % optimum

% do GD and draw steps
for t = 1:T
    g = [gx(x(1),x(2)); gy(x(1),x(2))];
    x = x - eta*g;

    traj(:,t+1) = x;

    % draw current step and gradient
    if t == 1
        htraj = plot(traj(1,1:t+1), traj(2,1:t+1), '-o', 'LineWidth',1.5, ...
                     'MarkerSize',4);
    else
        set(htraj, 'XData', traj(1,1:t+1), 'YData', traj(2,1:t+1));
    end

    title(sprintf('Gradient Descent: step %d/%d, f=%.4f', t, T, f(x(1),x(2))));
    drawnow;
end

axis equal; grid on;
xlabel('x'); ylabel('y');
legend({'Contours','Optimum','GD path'}, 'Location','northeastoutside');

% ---- loss vs iteration panel (separate figure) ----------------------------
figure('Color','w'); clf;
loss = arrayfun(@(k) f(traj(1,k), traj(2,k)), 1:size(traj,2));
plot(0:T, loss, '-o', 'LineWidth',1.5, 'MarkerSize',4);
xlabel('Iteration'); ylabel('f(x)');
title(sprintf('Loss vs Iteration (\\eta = %.3f)', eta));
grid on;

% ---- quick tips -----------------------------------------------------------
fprintf('\nTry changing eta to see behavior:\n');
fprintf('  Small eta  -> slow but steady\n');
fprintf('  Large eta  -> can overshoot or diverge\n\n');
end
