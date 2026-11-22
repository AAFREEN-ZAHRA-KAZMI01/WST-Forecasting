"""Patch the Time-Series-Library so that `--loss WST_AR`, `--loss WST_SAR` and `--loss FREDF` can be used with any model.
Run inside the repository folder. Idempotent."""
p = "exp/exp_long_term_forecasting.py"
s = open(p).read()
if "WSTLoss" not in s:
    old_crit = """    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion"""
    new_crit = """    def _select_criterion(self):
        loss = self.args.loss.upper()
        if loss.startswith("WST"):                              # whitened Student-t loss (our method)
            from wst_loss_torch import WSTLoss
            return WSTLoss(self.args.c_out, p=2, season=24 if loss.startswith("WST_SAR") else None).to(self.device)
        if loss == "FREDF":                                      # official FreDF objective (ICLR 2025)
            from wst_loss_torch import FreDFLoss
            return FreDFLoss()
        return nn.MSELoss()"""
    assert old_crit in s; s = s.replace(old_crit, new_crit)
    old_opt = """        model_optim = self._select_optimizer()
        criterion = self._select_criterion()"""
    new_opt = """        model_optim = self._select_optimizer()
        criterion = self._select_criterion()
        if len(list(criterion.parameters())) > 0:               # learnable loss parameters (Sigma, nu): own Adam group, fixed lr
            model_optim.add_param_group({"params": criterion.parameters(), "lr": 3e-3, "fixed_lr": True})"""
    assert old_opt in s; s = s.replace(old_opt, new_opt)
    old_val = "                loss = criterion(pred, true)\n"
    assert old_val in s
    s = s.replace(old_val, "                loss = torch.mean((pred - true) ** 2)   # model selection on validation MSE for every loss\n")
    open(p, "w").write(s)
s = open(p).read()
if "SAVE_PRED" not in s:                                     # pred.npy / true.npy are GBs on ECL and Traffic: off unless asked
    old_save = """        np.save(folder_path + 'pred.npy', preds)
        np.save(folder_path + 'true.npy', trues)"""
    assert old_save in s
    s = s.replace(old_save, """        if os.environ.get('SAVE_PRED'):
            np.save(folder_path + 'pred.npy', preds)
            np.save(folder_path + 'true.npy', trues)""")
    open(p, "w").write(s)
s = open(p).read()
if "mse_warm" not in s:                                      # loss names ending in _WC: MSE warm start (2 epochs) + MSE cool-down (2 epochs)
    old_c = """            model_optim.add_param_group({"params": criterion.parameters(), "lr": 3e-3, "fixed_lr": True})
"""
    assert old_c in s
    s = s.replace(old_c, old_c + """        mse_warm = mse_cool = 2 if self.args.loss.upper().endswith("_WC") else 0
        best_lr = [g["lr"] for g in model_optim.param_groups]
""")
    assert s.count("loss = criterion(outputs, batch_y)") == 2
    s = s.replace("loss = criterion(outputs, batch_y)",
                  "loss = torch.mean((outputs - batch_y) ** 2) if epoch < mse_warm else criterion(outputs, batch_y)")
    old_es = """            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:"""
    assert old_es in s
    s = s.replace(old_es, """            early_stopping(vali_loss, self.model, path)
            if early_stopping.counter == 0:                      # this epoch was selected: remember its learning rates
                best_lr = [g["lr"] for g in model_optim.param_groups]
            if early_stopping.early_stop:""")
    old_end = """        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model"""
    assert old_end in s
    s = s.replace(old_end, """        if mse_cool > 0:                                         # MSE cool-down from the selected model; kept only if validation MSE improves
            self.model.load_state_dict(torch.load(path + '/' + 'checkpoint.pth'))
            for g, lr in zip(model_optim.param_groups, best_lr): g["lr"] = lr
            for ce in range(mse_cool):
                self.model.train()
                for batch_x, batch_y, batch_x_mark, batch_y_mark in train_loader:
                    model_optim.zero_grad()
                    batch_x = batch_x.float().to(self.device); batch_y = batch_y.float().to(self.device)
                    batch_x_mark = batch_x_mark.float().to(self.device); batch_y_mark = batch_y_mark.float().to(self.device)
                    dec_inp = torch.zeros_like(batch_y[:, -self.args.pred_len:, :]).float()
                    dec_inp = torch.cat([batch_y[:, :self.args.label_len, :], dec_inp], dim=1).float().to(self.device)
                    outputs = self.model(batch_x, batch_x_mark, dec_inp, batch_y_mark)
                    f_dim = -1 if self.args.features == 'MS' else 0
                    outputs = outputs[:, -self.args.pred_len:, f_dim:]; batch_y = batch_y[:, -self.args.pred_len:, f_dim:]
                    loss = torch.mean((outputs - batch_y) ** 2)
                    loss.backward(); model_optim.step()
                vali_loss = self.vali(vali_data, vali_loader, criterion)
                print("MSE cool-down epoch {0} | Vali Loss: {1:.7f}".format(ce + 1, vali_loss))
                early_stopping(vali_loss, self.model, path)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model""")
    open(p, "w").write(s)
t = "utils/tools.py"
s = open(t).read()
if "fixed_lr" not in s:
    old = """        for param_group in optimizer.param_groups:
            param_group['lr'] = lr"""
    assert old in s
    s = s.replace(old, """        for param_group in optimizer.param_groups:
            if not param_group.get('fixed_lr', False):
                param_group['lr'] = lr""", 1)
    open(t, "w").write(s)
print("Time-Series-Library patched: --loss MSE | FREDF | WST_AR | WST_SAR | WST_AR_WC (MSE warm start + cool-down)")
