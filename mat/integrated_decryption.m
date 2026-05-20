function integrated_decryption()
    clc; clear; close all;

    %% 1. READ ENCRYPTED IMAGE & HD KEYS
    filename = 'integrated_encrypted.png';
    if ~exist(filename, 'file')
        error('Encrypted file %s not found.', filename);
    end
    cipher = im2uint8(imread(filename));
    [M, N, C] = size(cipher);
    total = M * N;

    if ~exist('HDIMAGES.png', 'file')
        error('Key file HDIMAGES.png not found. Decryption cannot proceed.');
    end
    hd_image = im2uint8(imread('HDIMAGES.png'));
    HD_RG = hd_image(:,:,1);
    HD_GB = hd_image(:,:,2);
    HD_BR = hd_image(:,:,3);

    R_final = cipher(:,:,1); G_final = cipher(:,:,2); B_final = cipher(:,:,3);

    %% 2. GENERATE GLOBAL KEYS (TENT & LOGISTIC)
    % TENT MAP (Confusion/Diffusion 1)
    mu = 1.99; x0 = 0.3456;
    tent = zeros(total * 8, 1); tent(1) = x0;
    for i = 2:length(tent)
        if tent(i-1) < 0.5
            tent(i) = mu * tent(i-1);
        else
            tent(i) = mu * (1 - tent(i-1));
        end
    end
    tent_key = uint8(mod(floor(tent(1:total) * 1e6), 256));
    perm_seq = tent(1:total * 8);
    tent_mask = reshape(tent_key, M, N);

    % LOGISTIC MAP (Inter-Channel)
    r_log = 3.99; x_log = 0.4567;
    logi = zeros(total, 1);
    for i = 1:total
        x_log = r_log * x_log * (1 - x_log);
        logi(i) = x_log;
    end
    logi_key = uint8(mod(floor(logi * 1e6), 256));
    logi_mask = reshape(logi_key, M, N);

    %% 3. EXTRACT ML MAP NAME
    fprintf('Extracting hidden map name from image...\n');
    extracted_map = extract_map_name(cipher);
    
    if isempty(extracted_map)
        fprintf('Warning: Could not extract map name. Falling back to default: Lorenz.\n');
        extracted_map = 'Lorenz';
    else
        fprintf('Successfully extracted map name: %s\n', extracted_map);
    end
    
    %% 4. REVERSE STAGE 9 (Final HD XOR Masking)
    fprintf('Reversing Stage 9 (Final HD XOR)...\n');
    HD1 = bitxor(HD_RG, logi_mask);
    HD2 = bitxor(HD_GB, logi_mask);
    HD3 = bitxor(HD_BR, logi_mask);

    R = bitxor(R_final, HD1);
    G = bitxor(G_final, HD2);
    B = bitxor(B_final, HD3);

    %% 5. REVERSE STAGE 8 (ML Map Feedback Diffusion)
    fprintf('Reversing Stage 8 (Feedback Diffusion using %s)...\n', extracted_map);
    K = zeros(total, 1);
    switch extracted_map
        case 'Lorenz'
            sigma=10; beta=8/3; rho=28; dt=0.01;
            x=1; y=1; z=1;
            for i=1:total
                x=x+dt*sigma*(y-x);
                y=y+dt*(x*(rho-z)-y);
                z=z+dt*(x*y-beta*z);
                K(i)=x;
            end
            K_key = uint8(mod(floor(abs(K)*1e6),256));
        case 'Gauss'
            x = 0.5234;
            for i=1:total
                if x == 0, x = 0.5; else, x = mod(1/x, 1); end
                K(i) = x;
            end
            K_key = uint8(mod(floor(K*255), 256));
        case 'Henon'
            a = 1.4; b = 0.3; x = 0.1; y = 0.1;
            for i=1:total
                x_new = 1 - a*x^2 + y; y = b*x; x = x_new;
                K(i) = x;
            end
            K_norm = (K + 1.5) / 3.0;
            K_key = uint8(mod(floor(K_norm*255), 256));
        case 'Chebyshev'
            x = 0.7891;
            for i=1:total
                x = cos(3 * acos(x)); K(i) = x;
            end
            K_norm = (K + 1) / 2;
            K_key = uint8(mod(floor(K_norm*255), 256));
        case 'Logistic'
            r = 3.99; x = 0.6789;
            for i=1:total
                x = r * x * (1 - x); K(i) = x;
            end
            K_key = uint8(mod(floor(K*255), 256));
        case 'Arnold'
            K_key = zeros(total, 1, 'uint8');
        otherwise
            fprintf('Unknown map. Defaulting to Lorenz.\n');
            sigma=10; beta=8/3; rho=28; dt=0.01;
            x=1; y=1; z=1;
            for i=1:total
                x=x+dt*sigma*(y-x); y=y+dt*(x*(rho-z)-y); z=z+dt*(x*y-beta*z); K(i)=x;
            end
            K_key = uint8(mod(floor(abs(K)*1e6),256));
    end
    K_mask = reshape(K_key, M, N);

    if ~strcmp(extracted_map, 'Arnold')
        R = reverse_feedback_diff(R, K_mask);
        G = reverse_feedback_diff(G, K_mask);
        B = reverse_feedback_diff(B, K_mask);
    else
        % Inverse Arnold's Cat Map
        out_R = R; out_G = G; out_B = B;
        for i = 0:M-1
            for j = 0:N-1
                x_new = mod(2*i - j, M) + 1;
                y_new = mod(-i + j, N) + 1;
                out_R(x_new, y_new) = R(i+1, j+1);
                out_G(x_new, y_new) = G(i+1, j+1);
                out_B(x_new, y_new) = B(i+1, j+1);
            end
        end
        R = out_R; G = out_G; B = out_B;
    end

    %% 6. REVERSE STAGE 6 (Tent XOR)
    fprintf('Reversing Stage 6 (Tent XOR)...\n');
    R = bitxor(R, tent_mask);
    G = bitxor(G, tent_mask);
    B = bitxor(B, tent_mask);

    %% 7. REVERSE CONFUSION (Rotation & Permutation)
    fprintf('Reversing Confusion (Rotation & Permutation)...\n');
    R = bit_rot_inv(R, tent_key);
    G = bit_rot_inv(G, tent_key);
    B = bit_rot_inv(B, tent_key);

    R = bit_perm_inv(R, perm_seq);
    G = bit_perm_inv(G, perm_seq);
    B = bit_perm_inv(B, perm_seq);

    %% 8. SAVE & SHOW
    decrypted = cat(3, R, G, B);
    imwrite(decrypted, 'integrated_decrypted.png');
    
    imshow(decrypted); title('Decrypted Image');
    fprintf('Decryption complete. Saved as integrated_decrypted.png\n');
end

%% HELPER FUNCTIONS (INVERSE)
function out = bit_perm_inv(ch, seq)
    [M,N]=size(ch);
    bits=de2bi(ch(:),8,'left-msb'); bits=bits(:);
    [~,p]=sort(seq);
    inv_p(p) = 1:length(p);
    bits=bits(inv_p);
    bits=reshape(bits,[],8);
    out=reshape(uint8(bi2de(bits,'left-msb')),M,N);
end

function out = bit_rot_inv(ch, key)
    [M,N]=size(ch); f=ch(:);
    for i=1:length(f)
        s=mod(double(key(i)),8);
        f(i)=bitor(bitshift(f(i),-s),bitshift(f(i),8-s));
    end
    out=reshape(f,M,N);
end

function out = reverse_feedback_diff(c, L)
    [M,N]=size(c); c=c(:); L=L(:);
    f=zeros(size(c),'uint8');
    f(1)=bitxor(c(1),L(1));
    for i=2:length(c)
        f(i)=bitxor(bitxor(c(i),L(i)),c(i-1));
    end
    out=reshape(f,M,N);
end
