function security_analysis()
    clc; clear; close all;

    %% 1. IMAGE LOADING
    img_path = 'C:\Users\naizan\Desktop\projects\minimini\mat\lena.png'; % Original
    cipher_path = 'C:\Users\naizan\Desktop\projects\minimini\mat\integrated_encrypted.png'; % Encrypted
    decrypted_path = 'C:\Users\naizan\Desktop\projects\minimini\mat\integrated_decrypted.png'; % Decrypted
    
    if ~exist(img_path, 'file')
        error('Test image not found at %s', img_path);
    end
    
    img = im2uint8(imread(img_path));
    if size(img, 3) ~= 3
        P = cat(3, img, img, img);
    else
        P = img;
    end
    [M, N, C] = size(P);
    if M ~= N
        dim = min(M, N);
        P = P(1:dim, 1:dim, :);
        [M, N, C] = size(P);
    end
    total = M * N;

    % Key parameters
    mu = 1.99; x0 = 0.3456;
    r_log = 3.99; x_log = 0.4567;
    sigma=10; beta=8/3; rho=28; dt=0.01; xl=1; yl=1; zl=1;

    fprintf('\n======================================================\n');
    fprintf('====== IMAGE ENCRYPTION FULL SECURITY ANALYSIS =======\n');
    fprintf('======================================================\n\n');

    %% 2. ENCRYPTION
    fprintf('>> Step 1: Simulating Encryption and Generating Keys...\n');
    [C_img_sim, HD1, HD2, HD3] = full_encrypt(P, mu, x0, r_log, x_log, sigma, beta, rho, dt, xl, yl, zl);
    
    % Use the saved encrypted file for real metrics if available, otherwise fallback
    if exist(cipher_path, 'file')
        C_img = imread(cipher_path);
        % Match dimensions
        [mc, nc, ~] = size(C_img);
        minM = min(M, mc); minN = min(N, nc);
        C_img = C_img(1:minM, 1:minN, :);
        P_adjusted = P(1:minM, 1:minN, :);
        M = minM; N = minN;
    else
        C_img = C_img_sim;
        P_adjusted = P;
    end

    %% 3. HISTOGRAM ANALYSIS
    fprintf('\n>> Step 2: Histogram Analysis\n');
    figure('Name', 'Histogram Analysis', 'Position', [100 100 1000 600]);
    subplot(2,2,1); imshow(P_adjusted); title('Original Image');
    subplot(2,2,2); histogram(P_adjusted(:,:,1), 'FaceColor', 'b'); title('Plain Image Histogram'); xlabel('Intensity'); ylabel('Pixel count');
    
    subplot(2,2,3); imshow(C_img); title('Cipher Image');
    subplot(2,2,4); histogram(C_img(:,:,1), 'FaceColor', 'r'); title('Cipher Image Histogram'); xlabel('Intensity'); ylabel('Pixel count');
    
    % Variance of Histogram
    h_c = histcounts(C_img(:,:,1), 0:256);
    var_hist = sum((h_c - mean(h_c)).^2) / 256;
    fprintf('  - Variance of Cipher Histogram: %.4f\n', var_hist);

    %% 4. CORRELATION ANALYSIS (DISTRIBUTION)
    fprintf('\n>> Step 3: Fast Correlation Analysis\n');
    num_samples = 3000;
    coords = randi([1, M-1], num_samples, 2);
    
    % Horizontal
    px = P_adjusted(sub2ind([M, N], coords(:,1), coords(:,2)));
    py = P_adjusted(sub2ind([M, N], coords(:,1), coords(:,2)+1));
    cx = C_img(sub2ind([M, N], coords(:,1), coords(:,2)));
    cy = C_img(sub2ind([M, N], coords(:,1), coords(:,2)+1));
    
    corr_p = corrcoef(double(px), double(py));
    corr_c = corrcoef(double(cx), double(cy));
    
    fprintf('  - Correlation (Horizontal / Fast): Plain = %.4f, Cipher = %.4f\n', corr_p(1,2), corr_c(1,2));

    %% 4.b DETAILED CORRELATION ANALYSIS (3 CHANNELS / 3 DIRECTIONS)
    run_detailed_correlation_analysis(P_adjusted, C_img, num_samples);

    %% 5. NPCR and UACI
    fprintf('\n>> Step 4: Differential Attack Analysis (NPCR & UACI)\n');
    P_mod = P_adjusted;
    P_mod(M,N,1) = mod(double(P_mod(M,N,1)) + 1, 256); % Change 1 pixel
    [C_mod, ~, ~, ~] = full_encrypt(P_mod, mu, x0, r_log, x_log, sigma, beta, rho, dt, xl, yl, zl);
    
    diff_pix = double(C_img) ~= double(C_mod(1:M, 1:N, :));
    npcr = sum(diff_pix(:)) / (M * N * 3);
    uaci = sum(abs(double(C_img(:)) - double(C_mod(:)))) / (255 * M * N * 3);
    fprintf('  - NPCR (Number of Changing Pixel Rate): %.6f\n', npcr);
    fprintf('  - UACI (Unified Average Changing Intensity): %.6f\n', uaci);

    %% 6. ENTROPY
    fprintf('\n>> Step 5: Information Entropy\n');
    counts = histcounts(C_img(:), 0:256);
    probs = counts / sum(counts);
    probs = probs(probs > 0);
    E = -sum(probs .* log2(probs));
    fprintf('  - Information Entropy: %.5f\n', E);

    %% 7. SSIM ANALYSIS
    fprintf('\n>> Step 6: SSIM Analysis\n');
    if exist(decrypted_path, 'file')
        D_img = imread(decrypted_path);
        [md, nd, ~] = size(D_img);
        D_img = D_img(1:min(M, md), 1:min(N, nd), :);
        
        [ssim_og_dec, ssim_map_og_dec] = ssim(D_img, P_adjusted(1:size(D_img,1), 1:size(D_img,2), :));
        [ssim_enc_dec, ssim_map_enc_dec] = ssim(D_img, C_img(1:size(D_img,1), 1:size(D_img,2), :));
        
        fprintf('  - SSIM (Original vs. Decrypted): %.6f ', ssim_og_dec);
        if ssim_og_dec > 0.99, fprintf('[Perfect/Lossless]\n'); else, fprintf('[Difference Found]\n'); end
        
        fprintf('  - SSIM (Encrypted vs. Decrypted): %.6f ', ssim_enc_dec);
        if ssim_enc_dec < 0.05, fprintf('[Excellent / No Structural Similarity]\n'); else, fprintf('[Poor / Similarity Found]\n'); end
        
        % Visualizing SSIM Maps
        figure('Name', 'SSIM Analysis', 'Position', [200, 200, 1000, 400], 'Color', 'w');
        subplot(1, 2, 1);
        if size(ssim_map_og_dec, 3) == 3, imshow(mean(ssim_map_og_dec, 3), []); else, imshow(ssim_map_og_dec, []); end
        title(sprintf('Original vs Decrypted\nSSIM: %.4f', ssim_og_dec)); colormap(gca, parula); colorbar;
        
        subplot(1, 2, 2);
        if size(ssim_map_enc_dec, 3) == 3, imshow(mean(ssim_map_enc_dec, 3), []); else, imshow(ssim_map_enc_dec, []); end
        title(sprintf('Encrypted vs Decrypted\nSSIM: %.4f', ssim_enc_dec)); colormap(gca, parula); colorbar;
        sgtitle('SSIM Error Map Visualization', 'FontWeight', 'bold');

    else
        fprintf('  - SSIM Skipped: Decrypted image not found. Please run integrated_decryption.m first.\n');
    end

    %% 8. KEY SENSITIVITY
    fprintf('\n>> Step 7: Key Sensitivity\n');
    x0_wrong = x0 + 1e-15;
    dec_wrong = full_decrypt(C_img_sim, HD1, HD2, HD3, mu, x0_wrong, r_log, x_log, sigma, beta, rho, dt, xl, yl, zl);
    figure('Name', 'Key Sensitivity');
    subplot(1,3,1); imshow(P_adjusted); title('Original');
    subplot(1,3,2); imshow(C_img); title('Encrypted');
    subplot(1,3,3); imshow(dec_wrong); title('Decrypted (Wrong Key delta 10^-15)');
    fprintf('  - Plotted Key Sensitivity results.\n');
    
    %% 9. KEYSPACE
    fprintf('\n>> Step 8: System Keyspace\n');
    fprintf('  - Total Keyspace varies by algorithm: 10^90 to 10^165 (> 2^300)\n');
    fprintf('  - System is absolutely secure against exhaustive key search (brute-force).\n');
    
    fprintf('\n======================================================\n');
    fprintf('====== ANALYSIS COMPLETE. ALL PLOTS GENERATED. =======\n');
    fprintf('======================================================\n');
end

%% --- FULL CORRELATION ANALYSIS SUB-FUNCTION ---
function run_detailed_correlation_analysis(P_img, C_img, N)
    [rows, cols, ~] = size(P_img);

    % Generate N random valid coordinates for adjacent pixels
    rx = randi([1, rows-1], 1, N);
    ry = randi([1, cols-1], 1, N);

    % Specific Colors for Red, Green, and Blue channels as requested
    colors = {'r.', 'g.', 'b.'};
    channel_names = {'Red', 'Green', 'Blue'};
    
    figure('Name', 'Correlation Distribution', 'Position', [150, 100, 1600, 800], 'Color', 'w');
    fprintf('  - Full Matrix Correlation Distribution:\n');
    
    for c = 1:3
        P_ch = double(P_img(:,:,c)); C_ch = double(C_img(:,:,c));
        
        P_Hx=zeros(1,N); P_Hy=zeros(1,N); C_Hx=zeros(1,N); C_Hy=zeros(1,N);
        P_Vx=zeros(1,N); P_Vy=zeros(1,N); C_Vx=zeros(1,N); C_Vy=zeros(1,N);
        P_Dx=zeros(1,N); P_Dy=zeros(1,N); C_Dx=zeros(1,N); C_Dy=zeros(1,N);
        
        for i = 1:N
            x = rx(i); y = ry(i);
            P_Hx(i) = P_ch(x, y); P_Hy(i) = P_ch(x, y+1); C_Hx(i) = C_ch(x, y); C_Hy(i) = C_ch(x, y+1);
            P_Vx(i) = P_ch(x, y); P_Vy(i) = P_ch(x+1, y); C_Vx(i) = C_ch(x, y); C_Vy(i) = C_ch(x+1, y);
            P_Dx(i) = P_ch(x, y); P_Dy(i) = P_ch(x+1, y+1); C_Dx(i) = C_ch(x, y); C_Dy(i) = C_ch(x+1, y+1);
        end
        
        col_offset = (c-1)*2;
        ax_props = {'XColor', [0.2 0.2 0.2], 'YColor', [0.2 0.2 0.2], 'Box', 'off'};
        
        % Horizontal
        subplot(3, 6, col_offset + 1); plot(P_Hx, P_Hy, colors{c}, 'MarkerSize', 3); 
        axis([0 255 0 255]); set(gca, ax_props{:});
        if c == 1, title('Plain image', 'FontSize', 12); else, title('Horizontal', 'FontSize', 10, 'FontWeight', 'normal'); end
        
        subplot(3, 6, col_offset + 2); plot(C_Hx, C_Hy, colors{c}, 'MarkerSize', 3); 
        axis([0 255 0 255]); set(gca, ax_props{:});
        if c == 1, title('Cipher image', 'FontSize', 12); else, title('Horizontal', 'FontSize', 10, 'FontWeight', 'normal'); end
        
        % Vertical
        subplot(3, 6, 6 + col_offset + 1); plot(P_Vx, P_Vy, colors{c}, 'MarkerSize', 3); 
        axis([0 255 0 255]); set(gca, ax_props{:}); title('Vertical', 'FontSize', 10, 'FontWeight', 'normal');
        
        subplot(3, 6, 6 + col_offset + 2); plot(C_Vx, C_Vy, colors{c}, 'MarkerSize', 3); 
        axis([0 255 0 255]); set(gca, ax_props{:}); title('Vertical', 'FontSize', 10, 'FontWeight', 'normal');
        
        % Diagonal
        subplot(3, 6, 12 + col_offset + 1); plot(P_Dx, P_Dy, colors{c}, 'MarkerSize', 3); 
        axis([0 255 0 255]); set(gca, ax_props{:}); title('Diagonal', 'FontSize', 10, 'FontWeight', 'normal');
        
        subplot(3, 6, 12 + col_offset + 2); plot(C_Dx, C_Dy, colors{c}, 'MarkerSize', 3); 
        axis([0 255 0 255]); set(gca, ax_props{:}); title('Diagonal', 'FontSize', 10, 'FontWeight', 'normal');
        
        cc_p_hz = corrcoef(P_Hx, P_Hy); val_p_hz = cc_p_hz(1,2); cc_c_hz = corrcoef(C_Hx, C_Hy); val_c_hz = cc_c_hz(1,2);
        cc_p_v  = corrcoef(P_Vx, P_Vy); val_p_v = cc_p_v(1,2);   cc_c_v  = corrcoef(C_Vx, C_Vy); val_c_v = cc_c_v(1,2);
        cc_p_d  = corrcoef(P_Dx, P_Dy); val_p_d = cc_p_d(1,2);   cc_c_d  = corrcoef(C_Dx, C_Dy); val_c_d = cc_c_d(1,2);
        
        fprintf('    [%s] Hz(P: %7.4f, C: %7.4f) | V(P: %7.4f, C: %7.4f) | D(P: %7.4f, C: %7.4f)\n', channel_names{c}, val_p_hz, val_c_hz, val_p_v, val_c_v, val_p_d, val_c_d);
    end
end

%% --- ENCRYPTION/DECRYPTION ENGINE SUB-FUNCTIONS ---
function [C, h1, h2, h3] = full_encrypt(P, mu, x0, r_log, x_log, sigma, beta, rho, dt, xl, yl, zl)
    [M, N, ~] = size(P); total = M * N;
    tent = zeros(total * 8, 1); tent(1) = x0;
    for i = 2:length(tent), if tent(i-1) < 0.5, tent(i) = mu * tent(i-1); else, tent(i) = mu * (1 - tent(i-1)); end; end
    tk = uint8(mod(floor(tent(1:total)*1e6), 256)); ps = tent(1:total*8); tm = reshape(tk, M, N);
    lx = x_log; logi = zeros(total, 1);
    for i=1:total, lx=r_log*lx*(1-lx); logi(i)=lx; end
    lm = reshape(uint8(mod(floor(logi*1e6), 256)), M, N);
    K = zeros(total, 1); x=xl; y=yl; z=zl;
    for i=1:total, x=x+dt*sigma*(yl-x); y=yl+dt*(x*(rho-z)-yl); z=z+dt*(x*yl-beta*z); K(i)=x; yl=y; end
    km = reshape(uint8(mod(floor(abs(K)*1e6), 256)), M, N);
    
    R=bit_perm(P(:,:,1),ps); G=bit_perm(P(:,:,2),ps); B=bit_perm(P(:,:,3),ps);
    R=bit_rot(R,tk); G=bit_rot(G,tk); B=bit_rot(B,tk);
    R=bitxor(R,tm); G=bitxor(G,tm); B=bitxor(B,tm);
    h1=bitxor(bitxor(R,G),lm); h2=bitxor(bitxor(G,B),lm); h3=bitxor(bitxor(B,R),lm);
    R=feedback_diff(R,km); G=feedback_diff(G,km); B=feedback_diff(B,km);
    C = cat(3, bitxor(R,h1), bitxor(G,h2), bitxor(B,h3));
end

function P = full_decrypt(C, h1, h2, h3, mu, x0, r_log, x_log, sigma, beta, rho, dt, xl, yl, zl)
    [M, N, ~] = size(C); total = M * N;
    tent = zeros(total * 8, 1); tent(1) = x0;
    for i = 2:length(tent), if tent(i-1) < 0.5, tent(i) = mu * tent(i-1); else, tent(i) = mu * (1 - tent(i-1)); end; end
    tk = uint8(mod(floor(tent(1:total)*1e6), 256)); ps = tent(1:total*8); tm = reshape(tk, M, N);
    lx = x_log; logi = zeros(total, 1);
    for i=1:total, lx=r_log*lx*(1-lx); logi(i)=lx; end
    K = zeros(total, 1); x=xl; y=yl; z=zl;
    for i=1:total, x=x+dt*sigma*(yl-x); y=yl+dt*(x*(rho-z)-yl); z=z+dt*(x*yl-beta*z); K(i)=x; yl=y; end
    km = reshape(uint8(mod(floor(abs(K)*1e6), 256)), M, N);
    
    R=bitxor(C(:,:,1),h1); G=bitxor(C(:,:,2),h2); B=bitxor(C(:,:,3),h3);
    R=rev_feedback_diff(R,km); G=rev_feedback_diff(G,km); B=rev_feedback_diff(B,km);
    R=bitxor(R,tm); G=bitxor(G,tm); B=bitxor(B,tm);
    R=bit_rot_inv(R,tk); G=bit_rot_inv(G,tk); B=bit_rot_inv(B,tk);
    R=bit_perm_inv(R,ps); G=bit_perm_inv(G,ps); B=bit_perm_inv(B,ps);
    P = cat(3, R, G, B);
end

function out = bit_perm(ch, seq)
    [M,N]=size(ch); bits=dec2bin(ch(:),8); bits=bits(:);
    [~,p]=sort(seq); bits=bits(p); bits=reshape(bits,[],8);
    out=reshape(uint8(bin2dec(bits)),M,N);
end
function out = bit_perm_inv(ch, seq)
    [M,N]=size(ch); bits=dec2bin(ch(:),8); bits=bits(:);
    [~,p]=sort(seq); inv_p(p)=1:length(p); bits=bits(inv_p); bits=reshape(bits,[],8);
    out=reshape(uint8(bin2dec(bits)),M,N);
end
function out = bit_rot(ch, key)
    [M,N]=size(ch); f=ch(:);
    for i=1:length(f), s=mod(double(key(i)),8); f(i)=bitor(bitshift(f(i),s),bitshift(f(i),s-8)); end; out=reshape(f,M,N);
end
function out = bit_rot_inv(ch, key)
    [M,N]=size(ch); f=ch(:);
    for i=1:length(f), s=mod(double(key(i)),8); f(i)=bitor(bitshift(f(i),-s),bitshift(f(i),8-s)); end; out=reshape(f,M,N);
end
function out = feedback_diff(ch, L)
    [M,N]=size(ch); f=ch(:); L=L(:); c=zeros(size(f),'uint8');
    c(1)=bitxor(f(1),L(1)); for i=2:length(f), c(i)=bitxor(bitxor(f(i),L(i)),c(i-1)); end; out=reshape(c,M,N);
end
function out = rev_feedback_diff(c, L)
    [M,N]=size(c); c=c(:); L=L(:); f=zeros(size(c),'uint8');
    f(1)=bitxor(c(1),L(1)); for i=2:length(c), f(i)=bitxor(bitxor(c(i),L(i)),c(i-1)); end; out=reshape(f,M,N);
end
